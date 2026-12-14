#!/usr/bin/env python
"""The tokenize stage reads its rejected-row predicate in Arrow: the kept rows, their ids and the column types must be
what the per-row :func:`is_valid_example` gave."""

import random

import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline.rejected_rows import is_valid_example, valid_token_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


class _WordTokenizer:
    name_or_path = "org/word-tokenizer"
    vocab_size = 32000
    eos_token_id = 7

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, add_special_tokens=True, truncation=False, max_length=None, **kwargs):
        ids = [2 + (len(word) * 31 + i) % 30000 for i, word in enumerate(text.split())]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _random_list(rng: random.Random) -> list[int | None] | None:
    if rng.random() < 0.1:
        return None
    return [rng.choice([0, 0, 1, 2, 7, None]) for _ in range(rng.choice([0, 0, 1, 2, 5, 30]))]


@pytest.mark.parametrize("list_type", [pa.list_(pa.int32()), pa.large_list(pa.int64()), pa.list_(pa.int8())])
def test_valid_token_rows_matches_is_valid_example(list_type):
    """Null, empty and all-zero rows, null values, sliced arrays and several chunks, with and without a mask."""
    rng = random.Random(0)
    for _ in range(200):
        rows = rng.randint(1, 40)
        ids, mask = [_random_list(rng) for _ in range(rows)], [_random_list(rng) for _ in range(rows)]
        start = rng.randrange(rows)
        sliced_ids, sliced_mask = pa.array(ids, list_type).slice(start), pa.array(mask, list_type).slice(start)
        cut = len(sliced_ids) // 2
        chunked_ids = pa.chunked_array([sliced_ids[:cut], sliced_ids[cut:]], list_type)
        chunked_mask = pa.chunked_array([sliced_mask[: cut // 2], sliced_mask[cut // 2 :]], list_type)
        expected = [
            is_valid_example({"input_ids": i, "attention_mask": m})
            for i, m in zip(ids[start:], mask[start:], strict=True)
        ]
        assert list(valid_token_rows(chunked_ids, chunked_mask)) == expected
        expected = [is_valid_example({"input_ids": i}) for i in ids[start:]]
        assert list(valid_token_rows(chunked_ids)) == expected


@pytest.mark.parametrize("num_proc", [1, 2])
def test_text_bake_keeps_rows_ids_and_types(num_proc):
    texts = ["", "one", "  ", "a few real words here", None, "x " * 300, "last row"] * 300
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=64, num_proc=num_proc)
    tokenizer = _WordTokenizer()

    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)

    expected = [
        tokenizer(text)["input_ids"][: config.max_length - 1] + [tokenizer.eos_token_id] for text in texts if text
    ]
    assert tokenized["input_ids"] == expected
    assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]
    assert tokenized.features["input_ids"].feature.dtype == "int32"
    assert tokenized.features["attention_mask"].feature.dtype == "int8"
    assert tokenized.format["type"] is None
