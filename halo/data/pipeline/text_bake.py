"""The raw-text bake in forked workers: each worker reads its rows of the source's Arrow table, which it shares with
the process that forked it, encodes them with the raw-text batch map, packs them when the bake packs, and writes its
own Arrow file. No map cache, no rejected-row filter pass, no pickled tokenizer or shard, and a packed bake's files are
the artifact's own. The rows, ids, types and order are those of the coordinated map, filter and pack."""

import json
import logging
import multiprocessing
import os
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, concatenate_datasets
from datasets import config as datasets_config
from datasets.arrow_writer import ArrowWriter
from datasets.utils.py_utils import asdict

from halo.data.pipeline.coordinated_map import _PACK_BATCH_ROWS, _TRL_PACKERS
from halo.data.pipeline.rejected_rows import valid_token_rows

logger = logging.getLogger(__name__)

# The rows a tokenize-only worker hands the batch map at once: the map's default batch, so each batch's id width is
# the one the map chose.
_TOKENIZE_BATCH_ROWS = _PACK_BATCH_ROWS

# The work a forked worker runs, set just before the pool forks so every worker inherits it instead of unpickling it.
_FORKED_WORK: list[Callable[[Any], Any]] = []


def _run_forked_job(job: Any) -> Any:
    return _FORKED_WORK[0](job)


def run_forked(work: Callable[[Any], Any], jobs: Sequence[Any], num_proc: int) -> list[Any]:
    """``work`` over ``jobs`` in up to ``num_proc`` forked workers, results in job order. ``work`` and everything it
    reads are inherited through the fork: only the jobs and the results cross a pipe."""
    if num_proc <= 1 or len(jobs) <= 1:
        return [work(job) for job in jobs]
    _FORKED_WORK[:] = [work]
    try:
        pool = multiprocessing.get_context("fork").Pool(min(num_proc, len(jobs)))
        try:
            results = pool.map(_run_forked_job, jobs, chunksize=1)
        finally:
            pool.close()
            pool.join()
    finally:
        _FORKED_WORK.clear()
    return results


def forked_text_column(dataset: Dataset, text_field: str) -> pa.ChunkedArray | None:
    """``dataset``'s text column as stored, for workers to read through the fork; None where the bake cannot take it
    so: rows selected through an indices mapping, or a column that is not Arrow strings."""
    if dataset._indices is not None or text_field not in dataset.column_names:
        return None
    column = dataset.data.table.column(text_field)
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return None
    return column


def content_rows(column: pa.ChunkedArray) -> np.ndarray:
    """The rows holding a non-empty text: the rows the raw-text map does not reject."""
    kept = pc.fill_null(pc.greater(pc.binary_length(column), 0), False)
    return np.flatnonzero(kept.to_numpy(zero_copy_only=False))


def balanced_cuts(weights: np.ndarray, parts: int) -> list[int]:
    """Cut points ``[0, ..., len(weights)]`` splitting ``weights`` into at most ``parts`` contiguous non-empty runs,
    each cut at the unit boundary nearest its share of the total."""
    units = len(weights)
    parts = max(1, min(parts, units))
    ends = np.cumsum(weights, dtype=np.float64)
    total = ends[-1] if units else 0.0
    cuts = [0]
    for part in range(1, parts):
        target = total * part / parts
        cut = int(np.searchsorted(ends, target))
        if cut < units and (cut == 0 or abs(ends[cut] - target) < abs(ends[cut - 1] - target)):
            cut += 1
        cut = min(max(cut, cuts[-1] + 1), units - (parts - part))
        cuts.append(cut)
    cuts.append(units)
    return cuts


def _unit_weights(column: pa.ChunkedArray, rows: np.ndarray, unit_rows: int) -> np.ndarray:
    """Text bytes per run of ``unit_rows`` of ``rows``, the encode's cost."""
    lengths = pc.fill_null(pc.binary_length(column), 0).to_numpy(zero_copy_only=False)[rows]
    starts = np.arange(0, len(rows), unit_rows)
    return np.add.reduceat(lengths, starts) if len(rows) else np.zeros(0)


def _write_tables(path: str, tables: Callable[[], Any]) -> int:
    """Each table ``tables`` yields to one Arrow file, typed by the first as a map's writer types it; its rows."""
    writer = ArrowWriter(path=path)
    try:
        for table in tables():
            writer.write_table(table)
        rows, _ = writer.finalize()
    finally:
        writer.close()
    return rows


def _shard_name(index: int, count: int) -> str:
    return f"data-{index:05d}-of-{count:05d}.arrow"


def _load_shards(paths: Sequence[str]) -> Dataset:
    shards = [Dataset.from_file(path) for path in paths]
    return shards[0] if len(shards) == 1 else concatenate_datasets(shards)


def forked_tokenize(
    column: pa.ChunkedArray, process_batch: Callable[[list[Any]], pa.Table], out_dir: str, num_proc: int
) -> Dataset:
    """The raw-text map of ``process_batch`` over every row of ``column`` and the filter of its rejected rows, in
    forked workers that each write one Arrow file of ``out_dir``: the rows the map and filter keep, in order."""
    rows = np.arange(len(column))
    weights = _unit_weights(column, rows, _TOKENIZE_BATCH_ROWS)
    cuts = balanced_cuts(weights, num_proc)
    jobs = list(range(len(cuts) - 1))
    paths = [os.path.join(out_dir, _shard_name(job, len(jobs))) for job in jobs]

    def work(job: int) -> int:
        first, last = cuts[job] * _TOKENIZE_BATCH_ROWS, min(cuts[job + 1] * _TOKENIZE_BATCH_ROWS, len(column))

        def tables():
            for start in range(first, last, _TOKENIZE_BATCH_ROWS):
                texts = column.slice(start, min(_TOKENIZE_BATCH_ROWS, last - start)).to_pylist()
                table = process_batch(texts)
                keep = valid_token_rows(table.column("input_ids"), table.column("attention_mask"))
                yield table if keep.all() else table.filter(pa.array(keep))

        return _write_tables(paths[job], tables)

    os.makedirs(out_dir, exist_ok=True)
    run_forked(work, jobs, num_proc)
    return _load_shards(paths)


def forked_tokenize_and_pack(
    column: pa.ChunkedArray,
    process_batch: Callable[[list[Any]], pa.Table],
    seq_length: int,
    strategy: str,
    out_dir: str,
    num_proc: int,
) -> Dataset:
    """The raw-text map of ``process_batch``, the filter of its rejected rows and TRL's pack of each
    :data:`_PACK_BATCH_ROWS` kept documents, in forked workers that each pack a contiguous run of those batches into
    one Arrow file of ``out_dir``. ``process_batch`` must keep every non-empty text, as one appending an EOS does, so
    the kept documents, and so the batches, are known from the text column before any encoding."""
    kept = content_rows(column)
    if not len(kept):
        raise ValueError("Cannot pack the split: every text is empty or missing.")
    packer = _TRL_PACKERS[strategy]
    weights = _unit_weights(column, kept, _PACK_BATCH_ROWS)
    cuts = balanced_cuts(weights, num_proc)
    jobs = list(range(len(cuts) - 1))
    paths = [os.path.join(out_dir, _shard_name(job, len(jobs))) for job in jobs]

    def work(job: int) -> int:
        def tables():
            for batch in range(cuts[job], cuts[job + 1]):
                rows = kept[batch * _PACK_BATCH_ROWS : (batch + 1) * _PACK_BATCH_ROWS]
                # Taken from the batch's own span: a take over the whole chunked column walks every chunk.
                span = column.slice(rows[0], rows[-1] - rows[0] + 1)
                documents = process_batch(span.take(pa.array(rows - rows[0])).to_pylist())
                if len(documents) != len(rows):
                    raise RuntimeError(f"the raw-text map returned {len(documents)} rows for {len(rows)} texts")
                yield packer(documents.drop_columns(["attention_mask"]), seq_length)

        return _write_tables(paths[job], tables)

    os.makedirs(out_dir, exist_ok=True)
    run_forked(work, jobs, num_proc)
    return _load_shards(paths)


def saved_in_place(dataset: Dataset, split_dir: str) -> bool:
    """Whether every file ``dataset`` reads is a save_to_disk-named data file in ``split_dir``."""
    files = [entry["filename"] for entry in dataset.cache_files]
    return bool(files) and all(
        os.path.dirname(os.path.abspath(path)) == os.path.abspath(split_dir)
        and os.path.basename(path).startswith("data-")
        for path in files
    )


def write_saved_layout(dataset: Dataset, split_dir: str) -> None:
    """``state.json`` and ``dataset_info.json`` for a dataset whose data files already sit in ``split_dir``, as
    ``Dataset.save_to_disk`` writes them, so ``load_from_disk`` reads the files in their order."""
    state = {
        key: dataset.__dict__[key]
        for key in ["_fingerprint", "_format_columns", "_format_kwargs", "_format_type", "_output_all_columns"]
    }
    state["_split"] = str(dataset.split) if dataset.split is not None else dataset.split
    state["_data_files"] = [{"filename": os.path.basename(entry["filename"])} for entry in dataset.cache_files]
    with open(os.path.join(split_dir, datasets_config.DATASET_STATE_JSON_FILENAME), "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)
    info = asdict(dataset._info)
    with open(os.path.join(split_dir, datasets_config.DATASET_INFO_FILENAME), "w", encoding="utf-8") as handle:
        json.dump({key: info[key] for key in sorted(info)}, handle, indent=2)


def write_dataset_dict(splits: dict[str, Dataset], output_dir: str) -> None:
    """``DatasetDict(splits).save_to_disk(output_dir)``, a split already saved in place getting only its JSON files."""
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, datasets_config.DATASETDICT_JSON_FILENAME), "w", encoding="utf-8") as handle:
        json.dump({"splits": list(splits)}, handle)
    for name, split in splits.items():
        split_dir = os.path.join(output_dir, name)
        if saved_in_place(split, split_dir):
            write_saved_layout(split, split_dir)
        else:
            split.save_to_disk(split_dir)
