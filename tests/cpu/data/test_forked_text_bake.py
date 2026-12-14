#!/usr/bin/env python
"""The raw-text bake in forked workers (:mod:`halo.data.pipeline.text_bake`) against the coordinated map, filter and
pack it replaces: the same rows, ids, seq_lengths, column types and order at any worker count, and a packed artifact
written in place that ``load_from_disk`` reads as ``save_to_disk``'s."""

import json
import os
import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_dataset, load_from_disk

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.text_bake import balanced_cuts, content_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import load_local_parquet
from halo.data.preprocessed.tokenization import tokenize_and_pack_text, tokenize_dataset

_SEQ_LENGTH = 64


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


class _WordTokenizer:
    name_or_path = "org/word-tokenizer"
    vocab_size = 32000
    eos_token_id = 7
    pad_token_id = 0
    chat_template = None

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, add_special_tokens=True, truncation=False, max_length=None, **kwargs):
        ids = [2 + (len(word) * 31 + i) % 30000 for i, word in enumerate(text.split())]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _texts(rows: int, seed: int = 0) -> list[str | None]:
    """Empty, blank, missing, short and over-``_SEQ_LENGTH`` documents; not a multiple of the 1000-row batch."""
    rng = random.Random(seed)
    pool = ["", "  ", None, "one", "a few real words here", "x " * 300, "y z " * 20]
    return [
        rng.choice(pool)
        if rng.random() < 0.3
        else " ".join("w" * rng.randint(1, 9) for _ in range(rng.randint(1, 90)))
        for _ in range(rows)
    ]


def _on_disk(tmp_path, texts) -> Dataset:
    Dataset.from_dict({"id": [str(i) for i in range(len(texts))], "text": texts}).save_to_disk(tmp_path / "source")
    return load_from_disk(str(tmp_path / "source"))


def _config(num_proc: int, **overrides) -> PreprocessingConfig:
    values = {
        "model_name_or_path": "fake/model",
        "mode": "text",
        "max_length": _SEQ_LENGTH,
        "pack_sequences": True,
        "packing_strategy": "bfd",
        "num_proc": num_proc,
    }
    return PreprocessingConfig(**(values | overrides))


def _rows(dataset: Dataset) -> dict[str, list]:
    return {name: dataset[name] for name in dataset.column_names}


def _schema(dataset: Dataset) -> pa.Schema:
    return dataset.with_format("arrow")[:1].schema.remove_metadata()


@pytest.mark.parametrize("num_proc", [2, 3, 5])
def test_forked_tokenize_matches_the_coordinated_map_and_filter(tmp_path, num_proc):
    source = _on_disk(tmp_path, _texts(2_503))
    tokenizer = _WordTokenizer()
    expected = tokenize_dataset(source, tokenizer, _config(1, pack_sequences=False))
    forked = tokenize_dataset(source, tokenizer, _config(num_proc, pack_sequences=False))
    assert len(forked.cache_files) == min(num_proc, 3), forked.cache_files
    assert _rows(forked) == _rows(expected)
    assert forked.features == expected.features
    assert _schema(forked) == _schema(expected)
    assert forked.format == expected.format


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("num_proc", [2, 4])
def test_forked_pack_matches_tokenize_then_pack(tmp_path, strategy, num_proc):
    source = _on_disk(tmp_path, _texts(4_321, seed=num_proc))
    tokenizer = _WordTokenizer()
    config = _config(num_proc, packing_strategy=strategy)
    tokenized = tokenize_dataset(source, tokenizer, _config(1, packing_strategy=strategy))
    expected = coordinated_pack(tokenized, seq_length=_SEQ_LENGTH, strategy=strategy, num_proc=1)
    packed = tokenize_and_pack_text(source, tokenizer, config, "train", None)
    assert packed is not None
    assert _rows(packed) == _rows(expected)
    assert packed.features == expected.features
    assert _schema(packed) == _schema(expected)


def test_pack_without_eos_keeps_the_two_passes(tmp_path):
    """A text may then encode to nothing and leave the pack's batches unknown up front."""
    source = _on_disk(tmp_path, _texts(50))
    assert tokenize_and_pack_text(source, _WordTokenizer(), _config(2, append_eos=False), "train", None) is None


def test_selected_rows_keep_the_coordinated_map(tmp_path):
    """An indices mapping is not the stored table's row order."""
    source = _on_disk(tmp_path, _texts(50)).select(range(49, -1, -1))
    assert tokenize_and_pack_text(source, _WordTokenizer(), _config(2), "train", None) is None


def test_every_text_empty_is_refused(tmp_path):
    source = _on_disk(tmp_path, ["", None, ""])
    with pytest.raises(ValueError, match="Every example"):
        tokenize_and_pack_text(source, _WordTokenizer(), _config(2), "train", None)


def test_packed_artifact_written_in_place_loads_as_the_saved_one(tmp_path):
    source = _on_disk(tmp_path, _texts(3_100))
    tokenizer = _WordTokenizer()
    preprocess_dataset(source, tokenizer, _config(1), output_dir=str(tmp_path / "saved"))
    preprocess_dataset(source, tokenizer, _config(3), output_dir=str(tmp_path / "in_place"))
    saved, in_place = load_from_disk(str(tmp_path / "saved")), load_from_disk(str(tmp_path / "in_place"))
    assert list(in_place) == list(saved) == ["train"]
    assert _rows(in_place["train"]) == _rows(saved["train"])
    assert in_place["train"].features == saved["train"].features
    assert in_place["train"].format == saved["train"].format
    split_files = sorted(os.listdir(tmp_path / "in_place" / "train"))
    assert split_files == ["data-00000-of-00003.arrow", "data-00001-of-00003.arrow", "data-00002-of-00003.arrow"] + [
        "dataset_info.json",
        "state.json",
    ]
    state = json.loads((tmp_path / "in_place" / "train" / "state.json").read_text())
    reference = json.loads((tmp_path / "saved" / "train" / "state.json").read_text())
    assert set(state) == set(reference)
    assert [entry["filename"] for entry in state["_data_files"]] == split_files[:3]
    info = json.loads((tmp_path / "in_place" / "train" / "dataset_info.json").read_text())
    assert info["features"] == json.loads((tmp_path / "saved" / "train" / "dataset_info.json").read_text())["features"]
    metadata = json.loads((tmp_path / "in_place" / "metadata.json").read_text())
    assert metadata["total_train_examples"] == len(saved["train"])


def test_local_parquet_loads_as_the_parquet_builder(tmp_path):
    texts = _texts(700)
    path = str(tmp_path / "sample.parquet")
    pq.write_table(pa.table({"id": [str(i) for i in range(len(texts))], "text": texts}), path)
    expected = load_dataset("parquet", data_files=path, cache_dir=str(tmp_path / "builder"))["train"]
    loaded = load_local_parquet(path)
    assert loaded.features == expected.features
    assert _rows(loaded) == _rows(expected)
    assert str(loaded.split) == "train"


def test_content_rows_are_the_non_empty_texts():
    column = pa.chunked_array([["a", "", None], ["bb", None, "c"]])
    assert content_rows(column).tolist() == [0, 3, 5]


@pytest.mark.parametrize("seed", range(20))
def test_balanced_cuts_split_every_unit_once(seed):
    rng = np.random.default_rng(seed)
    weights = rng.integers(0, 100, size=int(rng.integers(1, 60)))
    parts = int(rng.integers(1, 20))
    cuts = balanced_cuts(weights, parts)
    assert cuts[0] == 0 and cuts[-1] == len(weights)
    assert len(cuts) - 1 == min(parts, len(weights))
    assert all(a < b for a, b in zip(cuts, cuts[1:], strict=False))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
