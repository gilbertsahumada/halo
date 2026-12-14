#!/usr/bin/env python
"""The gigatoken batch encoder must give the ids the tokenizer's own call gives, on every text, and send what it cannot
prove through the memoized encoder."""

import pickle
import random
from types import SimpleNamespace

import pytest
import yaml
from datasets import Dataset

from halo.data.pipeline import byte_level_bpe, native_bpe
from halo.data.pipeline.native_bpe import native_batch_encoder_factory
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer
from tests.cpu.data.test_byte_level_bpe import (
    MARKER_PIECES,
    PIECES,
    REALISTIC,
    SPECIALS,
    _gemma_like,
    _marker_texts,
    _qwen_like,
    _texts,
)

pytestmark = pytest.mark.skipif(native_bpe.gigatoken is None, reason="gigatoken is not installed")


def _rows() -> list[dict]:
    rows = yaml.safe_load((REPO_ROOT / "scripts/benchmarks/reference/rows.yaml").read_text(encoding="utf-8"))["rows"]
    return [row for row in rows if row["id"].endswith("-tokenization-cpu16")]


def _row_tokenizer(row: dict):
    return load_cached_tokenizer(row["model"]["id"], revision=row["model"]["revision"])


def _reference(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]


def _encoded_rows(encoder, texts: list[str]) -> list[list[int]]:
    ids, offsets = encoder(texts)
    return [ids[offsets[index] : offsets[index + 1]].tolist() for index in range(len(texts))]


def _fuzz_texts(tokenizer, seed: int) -> list[str]:
    """Web-like text, random mixes of every split rule, added tokens' content mid-text, long whitespace runs, code
    points outside the checked tables, decomposed accents, and the marker char."""
    rng = random.Random(seed)
    specials = [token for token in tokenizer.all_special_tokens if isinstance(token, str)][:8]
    texts = [*REALISTIC, *_texts(1500, seed=seed), *_marker_texts(500, seed=seed + 1)]
    texts += ["".join(rng.choices(REALISTIC, k=rng.randrange(1, 12))) for _ in range(300)]
    texts += ["".join(rng.choices(REALISTIC + PIECES + MARKER_PIECES, k=400)) for _ in range(20)]
    texts += [f"before {special} after" for special in [*specials, *SPECIALS]]
    texts += [" " * 5000, "\n" * 3000 + "x", "\t  " * 1000, "a" + " " * 999 + "b", "é" * 300]
    texts += ["͸ unassigned", "\U000e0080", "▁" * 50 + "x"]
    return [text for text in texts if text]


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row["id"].removesuffix("-tokenization-cpu16"))
def test_competition_tokenizers_encode_natively_with_the_same_ids(row):
    """Every CPU row's tokenizer, at its pinned revision, loads into gigatoken and gives its own call's ids, whether a
    text goes through gigatoken or through the memoized encoder."""
    tokenizer = _row_tokenizer(row)
    encoder = native_batch_encoder_factory(tokenizer)()
    assert encoder._backend is not None
    texts = _fuzz_texts(tokenizer, seed=21)
    assert sum(map(encoder._memoized.passes_unchanged, texts)) > len(texts) // 5
    for start in range(0, len(texts), 97):
        batch = texts[start : start + 97]
        for text, ids in zip(batch, _encoded_rows(encoder, batch), strict=True):
            assert ids == _reference(tokenizer, text), repr(text[:200])


# Contexts each rule of the checked split patterns tells apart, as in test_byte_level_bpe's split check.
CONTEXTS = ["a{c}", "{c}A", "Aa{c}a", "́{c}", "1{c}1", "11{c}111", " {c}", "{c} ", "{c}{c}", "\n{c}\n", "a'{c}"]
CONTEXTS += ["A'{c}{c}", "{c}'s", " {c}a", "x\t{c}\r\n", "!{c}/\n", "{c}▁ "]


@pytest.mark.parametrize(
    "row_id", ["qwen3-4b", "gpt-oss-20b", "mistral-small-4", "gemma4-26b-a4b"], ids=lambda row_id: row_id
)
def test_native_ids_match_on_every_code_point_it_takes(row_id):
    """Every code point gigatoken may see, in each context the pipelines' rules tell apart, encodes to the tokenizer's
    ids. The four tokenizers cover the checked splits (Qwen's, o200k, tekken) and the marker pipeline."""
    row = next(row for row in _rows() if row["id"] == f"{row_id}-tokenization-cpu16")
    tokenizer = _row_tokenizer(row)
    encoder = native_batch_encoder_factory(tokenizer)()
    assert encoder._backend is not None
    passes = encoder._memoized.passes_unchanged
    # A code point's contexts in one string; one the encoder would not take as given (an added token's content, a
    # sequence NFC rewrites, a code point outside the checked tables) never reaches gigatoken.
    pieces = ["|".join(context.format(c=chr(cp)) for context in CONTEXTS) for cp in range(0x110000)]
    pieces = [piece for piece in pieces if passes(piece)]
    assert len(pieces) > 270_000
    probes = ["|".join(pieces[start : start + 256]) for start in range(0, len(pieces), 256)]
    assert all(map(passes, probes))
    for start in range(0, len(probes), 64):
        batch = probes[start : start + 64]
        expected = tokenizer(batch, add_special_tokens=False, truncation=False)["input_ids"]
        assert _encoded_rows(encoder, batch) == expected, f"probe batch at {start}"


class _Shifted:
    """A backend whose every id is one off."""

    def __init__(self, backend) -> None:
        self._backend = backend

    def encode_batch(self, texts, parallel):
        return self._backend.encode_batch(texts, parallel=parallel) + 1


def test_a_backend_that_diverges_is_not_used(tmp_path, monkeypatch):
    """A probe text gigatoken encodes differently leaves the memoized encoder in charge, with the tokenizer's ids."""
    tokenizer = _qwen_like(tmp_path)
    load = native_bpe.gigatoken.Tokenizer.from_json
    monkeypatch.setattr(
        native_bpe.gigatoken.Tokenizer, "from_json", lambda data: SimpleNamespace(backend=_Shifted(load(data).backend))
    )
    monkeypatch.setattr(native_bpe, "_BACKENDS", {})
    encoder = native_batch_encoder_factory(tokenizer)()
    assert encoder._backend is None
    texts = _texts(200, seed=5)
    assert _encoded_rows(encoder, texts) == [_reference(tokenizer, text) for text in texts]


def test_without_gigatoken_the_memoized_encoder_encodes(tmp_path, monkeypatch):
    tokenizer = _gemma_like(tmp_path)
    monkeypatch.setattr(native_bpe, "gigatoken", None)
    monkeypatch.setattr(native_bpe, "_BACKENDS", {})
    encoder = native_batch_encoder_factory(tokenizer)()
    assert encoder._backend is None
    texts = _marker_texts(200, seed=6)
    assert _encoded_rows(encoder, texts) == [_reference(tokenizer, text) for text in texts]


def test_a_tokenizer_without_a_memoized_encoder_gets_none(monkeypatch):
    monkeypatch.setattr(native_bpe, "raw_text_encoder_factory", lambda tokenizer: None)
    assert native_batch_encoder_factory(object()) is None


def test_encoder_survives_pickling_into_a_fresh_process_state(tmp_path, monkeypatch):
    """A worker that did not inherit the backend loads its own."""
    tokenizer = _qwen_like(tmp_path)
    encoder = native_batch_encoder_factory(tokenizer)()
    monkeypatch.setattr(native_bpe, "_BACKENDS", {})
    copy = pickle.loads(pickle.dumps(encoder))
    assert copy._backend is not None
    texts = _texts(100, seed=8)
    assert _encoded_rows(copy, texts) == [_reference(tokenizer, text) for text in texts]


def test_passes_unchanged_routes_what_the_memoized_encoder_cannot_split_as_given(tmp_path):
    byte_level = byte_level_bpe.raw_text_encoder_factory(_qwen_like(tmp_path))()
    assert byte_level.passes_unchanged("plain ascii")
    assert byte_level.passes_unchanged("café")
    assert not byte_level.passes_unchanged("café")
    assert not byte_level.passes_unchanged("x<|im_start|>y")
    assert not byte_level.passes_unchanged("͸")
    marker = byte_level_bpe.raw_text_encoder_factory(_gemma_like(tmp_path))()
    assert marker.passes_unchanged("a b▁c")
    assert not marker.passes_unchanged("a <|endoftext|> b")
    assert not marker.passes_unchanged("x\ud800")


@pytest.mark.parametrize("row_id", ["qwen3-4b", "gemma4-26b-a4b"])
@pytest.mark.parametrize(("append_eos", "truncate"), [(True, True), (True, False), (False, True)])
def test_text_batch_rows_with_a_real_tokenizer(row_id, append_eos, truncate):
    """Rejected rows between and at the ends, texts gigatoken takes and ones it does not, rows over the cap."""
    tokenizer = _row_tokenizer(next(row for row in _rows() if row["id"] == f"{row_id}-tokenization-cpu16"))
    texts = [None, "", *REALISTIC, "", "café <|im_end|> x", "word " * 300, None, "é" * 40, ""]
    max_length = 32

    table = build_text_batch_processor(tokenizer, max_length, append_eos=append_eos, truncate=truncate)(texts)

    expected = []
    for text in texts:
        if not text:
            expected.append([0])
            continue
        ids = _reference(tokenizer, text)
        cap = max_length - 1 if append_eos else max_length
        expected.append((ids[:cap] if truncate else ids) + ([tokenizer.eos_token_id] if append_eos else []))
    assert table.column("input_ids").to_pylist() == expected
    assert table.column("attention_mask").to_pylist() == [
        [0] if not text else [1] * len(row) for text, row in zip(texts, expected, strict=True)
    ]
    assert str(table.schema.field("input_ids").type) == "list<item: int32>"
    assert str(table.schema.field("attention_mask").type) == "list<item: int8>"


def test_forked_workers_bake_the_tokenizer_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    tokenizer = _row_tokenizer(next(row for row in _rows() if row["id"] == "gpt-oss-20b-tokenization-cpu16"))
    texts = ["", None, *_fuzz_texts(tokenizer, seed=30)[:600]]
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=64, num_proc=2)

    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)

    assert tokenized["input_ids"] == [
        _reference(tokenizer, text)[:63] + [tokenizer.eos_token_id] for text in texts if text
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
