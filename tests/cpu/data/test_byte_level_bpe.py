#!/usr/bin/env python
"""The raw-text encoder must give the ids the tokenizer's own call gives, on every text, and fall back where it cannot
prove that."""

import json
import pickle
import random

import pyarrow as pa
import pytest
import yaml
from datasets import Dataset
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import byte_level_bpe
from halo.data.pipeline.byte_level_bpe import (
    ByteLevelBpeEncoder,
    MarkerBpeEncoder,
    checked_marker_joins,
    checked_split_pattern,
    raw_text_encoder_factory,
)
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

NFC = normalizers.NFC()
QWEN_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# gpt-oss's o200k split, which Inkling 2 and Muse Spark and Glimmer share, and Mistral Small 4's tekken split, which
# Nemotron 3.5 shares.
O200K_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
TEKKEN_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
SPLITS = [QWEN_SPLIT, O200K_SPLIT, TEKKEN_SPLIT]
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<think>"]
# Composed and decomposed accents, other scripts, digits, emoji, odd whitespace and code, so every split rule fires.
PIECES = [
    "The",
    " quick",
    " brown",
    "fox",
    "'s",
    "'LL",
    "'Ve",
    " 12345",
    "3.14",
    "\n",
    "\n\n",
    "\r\n",
    "   ",
    "\t",
    " café",
    " café",
    "Ångström",
    " naïve",
    " ",
    " ",
    "　",
    "\u0085",
    "\x1c",
    " 東京",
    "日本語",
    " Привет",
    " مرحبا",
    " नमस्ते",
    " 🚀🔥",
    "—",
    "…",
    "“quoted”",
    "def f(x):",
    "    return x",
    "#!",
    "ſ",
    "K",
    "՘",
    "\U00010940",
    "\U0010fffd",
    "HTTPServer",
    "CamelCase",
    "'RE",
    "'ſ",
    " 1234567",
    "a/b\n",
    "/usr/lib/\r\n",
    "e\u0301",
    "\u0301",
    "ǅungla",
    "ʰa",
    "Ⅻ",
    "",
]


def _texts(count: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(PIECES) for _ in range(rng.randrange(1, 60))) for _ in range(count)]


def _qwen_like(
    tmp_path, normalizer: normalizers.Normalizer | None = NFC, pattern: str = QWEN_SPLIT, ignore_merges: bool = False
) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE())
    backend.normalizer = normalizer
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    backend.train_from_iterator(_texts(400, seed=1), trainer)
    backend.model.ignore_merges = ignore_merges
    path = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>").save_pretrained(path)
    return PreTrainedTokenizerFast.from_pretrained(path)


MARKER = "\u2581"
# What a SentencePiece-style pipeline treats apart: tags before spaces, space runs, literal markers, tabs.
MARKER_PIECES = ["</div> </p>", "> <", ">  </", "a>\t<b", f"{MARKER}{MARKER}x", f"x{MARKER} ", "   ", "\n \n"]


def _gemma_like(tmp_path, joined_byte: bool = False, ignore_merges: bool = False) -> PreTrainedTokenizerFast:
    """Gemma's pipeline in small: spaces replaced by the marker, a no-op split on spaces, then a byte-fallback BPE over
    the whole text, trained there so its merges also join chars to marker runs. ``joined_byte`` adds a merge of a
    byte-fallback token with the marker."""
    backend = Tokenizer(models.BPE(unk_token="<unk>", fuse_unk=True, byte_fallback=True))
    backend.normalizer = normalizers.Replace(" ", MARKER)
    backend.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous")
    trainer = trainers.BpeTrainer(vocab_size=700, special_tokens=["<unk>", *SPECIALS], limit_alphabet=60)
    backend.train_from_iterator([*_texts(400, seed=2), *MARKER_PIECES * 20], trainer)
    state = json.loads(backend.to_str())
    model = state["model"]
    for byte in range(256):
        model["vocab"].setdefault(f"<0x{byte:02X}>", len(model["vocab"]))
    model["vocab"].setdefault(MARKER, len(model["vocab"]))
    if joined_byte:
        model["vocab"]["<0xE2>" + MARKER] = len(model["vocab"])
        model["merges"].append(["<0xE2>", MARKER])
    model["ignore_merges"] = ignore_merges
    path = tmp_path / "marker-tokenizer"
    backend = Tokenizer.from_str(json.dumps(state))
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>").save_pretrained(path)
    return PreTrainedTokenizerFast.from_pretrained(path)


def _marker_texts(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    pieces = PIECES + MARKER_PIECES
    return ["".join(rng.choice(pieces) for _ in range(rng.randrange(1, 60))) for _ in range(count)]


def _encoder(tokenizer, expected: str = QWEN_SPLIT) -> ByteLevelBpeEncoder:
    pattern = checked_split_pattern(tokenizer)
    assert pattern == expected
    return ByteLevelBpeEncoder(tokenizer, pattern)


def _reference(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


@pytest.mark.parametrize(
    ("normalizer", "pattern", "ignore_merges"),
    [(NFC, QWEN_SPLIT, False), (None, QWEN_SPLIT, False), (None, O200K_SPLIT, True), (None, TEKKEN_SPLIT, True)],
    ids=["qwen-nfc", "qwen", "o200k", "tekken"],
)
def test_encoder_matches_the_tokenizer_call(tmp_path, normalizer, pattern, ignore_merges):
    tokenizer = _qwen_like(tmp_path, normalizer, pattern, ignore_merges)
    encoder = _encoder(tokenizer, pattern)
    texts = _texts(2000) + [f"a{special}b" for special in SPECIALS] + ["x<|im_start|>ý", "only ascii text"]
    for text in texts:
        assert encoder(text) == _reference(tokenizer, text), repr(text)


def test_encoder_survives_pickling(tmp_path):
    tokenizer = _qwen_like(tmp_path)
    encoder = pickle.loads(pickle.dumps(_encoder(tokenizer)))
    for text in _texts(200, seed=3):
        assert encoder(text) == _reference(tokenizer, text)


def test_other_pipelines_fall_back(tmp_path):
    """A pre-tokenizer, pattern or model the encoder has not been checked against gets no encoder."""
    tokenizer = _qwen_like(tmp_path)
    gpt2 = Tokenizer(models.BPE())
    gpt2.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    assert checked_split_pattern(PreTrainedTokenizerFast(tokenizer_object=gpt2)) is None
    other_pattern = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    other_pattern.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"\w+|\s+"), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    assert checked_split_pattern(PreTrainedTokenizerFast(tokenizer_object=other_pattern)) is None
    lowercased = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    lowercased.normalizer = normalizers.Lowercase()
    assert checked_split_pattern(PreTrainedTokenizerFast(tokenizer_object=lowercased)) is None
    assert checked_split_pattern(object()) is None


@pytest.mark.parametrize("pattern", SPLITS, ids=["qwen", "o200k", "tekken"])
def test_split_matches_the_tokenizers_split_on_every_safe_code_point(pattern):
    """Every code point the encoder does not route to the tokenizer splits as the tokenizer's own regex splits it, in
    each context the pattern's rules distinguish: letter cases, marks, digit runs, contractions, slashes and
    whitespace. The rest are the code points the encoder's Unicode tables may not share with the tokenizer's."""
    assert pattern in byte_level_bpe._CHECKED_SPLIT_PATTERNS
    native = pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False)
    split = byte_level_bpe._compile_split(pattern)
    contexts = [
        "a{c}",
        "{c}a",
        "A{c}",
        "{c}A",
        "Aa{c}a",
        "aA{c}A",
        "\u0301{c}",
        "{c}\u0301",
        "1{c}1",
        "11{c}111",
        "{c}1111",
        " {c}",
        "{c} ",
        "{c}{c}",
        "{c}{c}{c}",
        "\n{c}\n",
        "'{c}",
        "a'{c}",
        "A'{c}{c}",
        "a'l{c}",
        "a'{c}l",
        "{c}'s",
        "{c}'LL",
        " {c}a",
        "a {c}{c} b",
        "x\t{c}\r\n",
        "{c}/",
        "!{c}/\n",
        "/{c}\r",
    ]
    safe = [
        chr(cp) for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF and not byte_level_bpe._holds_unshared(chr(cp))
    ]
    assert len(safe) > 280_000
    block = 2048
    for start in range(0, len(safe), block):
        probe = "|".join(context.format(c=c) for c in safe[start : start + block] for context in contexts)
        assert [piece for piece, _ in native.pre_tokenize_str(probe)] == byte_level_bpe._split(split, probe), (
            f"code points {hex(ord(safe[start]))}..{hex(ord(safe[min(start + block, len(safe)) - 1]))}"
        )


def test_marker_encoder_matches_the_tokenizer_call(tmp_path):
    tokenizer = _gemma_like(tmp_path)
    joins = checked_marker_joins(tokenizer)
    assert joins, "the trained merges join some char to a marker run, so the encoder must keep those runs joined"
    encoder = MarkerBpeEncoder(tokenizer, joins)
    texts = [*_marker_texts(3000, seed=4), *(f"a {special} b" for special in SPECIALS), "x\ud800 y", "only ascii"]
    texts += ["".join(random.Random(seed).choices(" >a\u00e9\U0001f680\t" + MARKER, k=300)) for seed in range(200)]
    for text in texts:
        try:
            expected = _reference(tokenizer, text)
        except Exception as error:
            with pytest.raises(type(error)):
                encoder(text)
            continue
        assert encoder(text) == expected, repr(text)
    assert pickle.loads(pickle.dumps(encoder))(texts[0]) == _reference(tokenizer, texts[0])


def test_marker_pipelines_it_cannot_prove_fall_back(tmp_path):
    """A merge joining a byte-fallback token to the marker, whole-word lookup, another normalizer, or a byte-level
    pipeline gets no marker encoder; nor does a marker pipeline get a byte-level one."""
    assert checked_marker_joins(_gemma_like(tmp_path / "byte", joined_byte=True)) is None
    assert checked_marker_joins(_gemma_like(tmp_path / "whole", ignore_merges=True)) is None
    marker = _gemma_like(tmp_path / "plain")
    assert checked_split_pattern(marker) is None
    lowercased = Tokenizer.from_str(marker.backend_tokenizer.to_str())
    lowercased.normalizer = normalizers.Sequence([normalizers.Lowercase(), normalizers.Replace(" ", MARKER)])
    assert checked_marker_joins(PreTrainedTokenizerFast(tokenizer_object=lowercased)) is None
    split_on_digits = Tokenizer.from_str(marker.backend_tokenizer.to_str())
    split_on_digits.pre_tokenizer = pre_tokenizers.Digits(individual_digits=True)
    assert checked_marker_joins(PreTrainedTokenizerFast(tokenizer_object=split_on_digits)) is None
    assert checked_marker_joins(_qwen_like(tmp_path)) is None
    assert raw_text_encoder_factory(object()) is None


def test_an_unchecked_tokenizers_release_keeps_the_tokenizers_call(tmp_path, monkeypatch):
    tokenizer = _qwen_like(tmp_path)
    assert raw_text_encoder_factory(tokenizer) is not None
    monkeypatch.setattr(byte_level_bpe.tokenizers, "__version__", "0.99.0")
    assert raw_text_encoder_factory(tokenizer) is None


def test_a_tokenizer_whose_components_cannot_be_read_keeps_its_call(tmp_path, monkeypatch):
    def unreadable(component):
        raise ValueError("unreadable state")

    monkeypatch.setattr(byte_level_bpe, "_component", unreadable)
    assert raw_text_encoder_factory(_qwen_like(tmp_path)) is None


def _competition_rows() -> list[dict]:
    rows = yaml.safe_load((REPO_ROOT / "scripts/benchmarks/reference/rows.yaml").read_text(encoding="utf-8"))["rows"]
    return [row for row in rows if row["id"].endswith("-tokenization-cpu16")]


# Raw text of the kinds a web corpus holds, each rule of every pipeline firing somewhere.
REALISTIC = [
    "The Industrial Revolution began in Great Britain in the 1760s; by 1840, output had grown 12-fold.\n\n",
    "Größe, naïve façade, Ångström, ǅ, ﬁnance, İstanbul, ſ and K (Kelvin) — “quoted” ‘text’…",
    "東京は日本の首都です。人口は約1400万人。 中文测试：你好，世界！ 한국어 문장입니다.",
    "Привет, мир! Это тест. مرحبا بالعالم. שלום עולם. नमस्ते दुनिया। สวัสดีชาวโลก",
    "def main(argv):\n    for i in range(10):\n\t\tprint(f'{i:03d}')  # comment\r\n    return 0\n",
    "<div class=\"x\">  <p>Hi</p> </div>\n<a href='/usr/lib/x86_64'>link</a> 3.14159 1,000,000 0x1F",
    "Emoji 🚀🔥👩‍👩‍👧‍👦 🇺🇸 ✔️ and spaces      runs\t\t\ttabs\n\n\n\nnewlines \u00a0nbsp\u3000ideo",
    "I'm, you're, they've, he'll, she'd, IT'S, WE'LL, O'Neil's \"HTTPServer\" CamelCaseWords 2024-12-08T10:00Z",
    "e\u0301 a\u0308 \u1100\u1161 combining; math ∑∫√∞ ≠ ≤ ½ ² ³ Ⅻ ①; currency $€£¥₹ 100%",
]


@pytest.mark.parametrize("row", _competition_rows(), ids=lambda row: row["id"].removesuffix("-tokenization-cpu16"))
def test_competition_tokenizers_take_the_fast_path_with_the_same_ids(row):
    """Every CPU row's tokenizer, at its pinned revision, gets an encoder that gives its own call's ids."""
    tokenizer = load_cached_tokenizer(row["model"]["id"], revision=row["model"]["revision"])
    build = raw_text_encoder_factory(tokenizer)
    assert build is not None
    encoder = build()
    rng = random.Random(11)
    texts = [*REALISTIC, *_texts(1500, seed=9), *_marker_texts(500, seed=10)]
    texts += ["".join(rng.choices(REALISTIC, k=rng.randrange(1, 12))) for _ in range(300)]
    texts += ["".join(rng.choices(REALISTIC + PIECES + MARKER_PIECES, k=400)) for _ in range(20)]
    for text in texts:
        assert encoder(text) == _reference(tokenizer, text), repr(text[:200])


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("pipeline", ["byte-level", "marker"])
def test_text_bake_ids_match_the_tokenizer_call(tmp_path, num_proc, pipeline):
    tokenizer = _qwen_like(tmp_path) if pipeline == "byte-level" else _gemma_like(tmp_path)
    texts = ["", None, *_marker_texts(300, seed=5)]
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=64, num_proc=num_proc)

    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)

    expected = [_reference(tokenizer, text)[:63] + [tokenizer.eos_token_id] for text in texts if text]
    assert tokenized["input_ids"] == expected
    assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]
    assert tokenized.features["input_ids"].feature.dtype == "int32"
    assert tokenized.features["attention_mask"].feature.dtype == "int8"


@pytest.mark.parametrize(("append_eos", "truncate"), [(True, True), (True, False), (False, True)])
def test_text_batch_matches_the_row_rule(tmp_path, append_eos, truncate):
    """Each row as the per-row rule built it: ids, an EOS that survives truncation, the typed ``[0]`` rejection row for
    an empty or missing text; ``input_ids`` int32 and ``attention_mask`` int8, as a per-row map typed them."""
    tokenizer = _qwen_like(tmp_path)
    texts = ["", None, *_texts(50, seed=7), "<|im_start|>x", "x" * 400]
    max_length = 16

    table = build_text_batch_processor(tokenizer, max_length, append_eos=append_eos, truncate=truncate)(texts)

    expected_ids, expected_mask = [], []
    for text in texts:
        if not text:
            expected_ids.append([0])
            expected_mask.append([0])
            continue
        ids = _reference(tokenizer, text)
        cap = max_length - 1 if append_eos else max_length
        ids = (ids[:cap] if truncate else ids) + ([tokenizer.eos_token_id] if append_eos else [])
        expected_ids.append(ids)
        expected_mask.append([1] * len(ids))
    assert table.column("input_ids").to_pylist() == expected_ids
    assert table.column("attention_mask").to_pylist() == expected_mask
    assert table.schema.field("input_ids").type == pa.list_(pa.int32())
    assert table.schema.field("attention_mask").type == pa.list_(pa.int8())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
