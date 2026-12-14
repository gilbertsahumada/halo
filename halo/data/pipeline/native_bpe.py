"""Raw text to the ids a BPE fast tokenizer's own call gives, a batch at a time through gigatoken's Rust encoder, which
the Halo image installs with the ``gigatoken`` extra. Only a tokenizer :mod:`byte_level_bpe` has a memoized encoder for
gets one, built from the tokenizer's own in-memory pipeline, and only once gigatoken gives the tokenizer's ids on every
probe text. A text the memoized encoder would not split unchanged (one holding an added token's content, a code point
outside the checked Unicode tables, or a sequence the normalizer rewrites) goes through the memoized encoder, which
hands what it cannot prove to the tokenizer."""

import functools
import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from halo.data.pipeline.byte_level_bpe import raw_text_encoder_factory

try:
    import awkward
    import gigatoken
except ImportError:
    awkward = gigatoken = None

logger = logging.getLogger(__name__)

# Backends built in the process that builds the map, keyed by the pipeline's hash: a forked map worker finds its
# backend here instead of loading the tokenizer again.
_BACKENDS: dict[str, Any] = {}

# Every rule of the checked pipelines fires somewhere: cases, contractions, digit runs, marks, scripts, emoji, odd
# whitespace and code.
PROBE_TEXTS = (
    "The Industrial Revolution began in Great Britain in the 1760s; by 1840, output had grown 12-fold.\n\n",
    "Größe, naïve façade, Ångström, ǅ, ﬁnance, İstanbul, ſ and K (Kelvin) — “quoted” ‘text’…",
    "東京は日本の首都です。人口は約1400万人。 中文测试：你好，世界！ 한국어 문장입니다.",
    "Привет, мир! Это тест. مرحبا بالعالم. שלום עולם. नमस्ते दुनिया। สวัสดีชาวโลก",
    "def main(argv):\n    for i in range(10):\n\t\tprint(f'{i:03d}')  # comment\r\n    return 0\n",
    "<div class=\"x\">  <p>Hi</p> </div>\n<a href='/usr/lib/x86_64'>link</a> 3.14159 1,000,000 0x1F",
    "Emoji 🚀🔥👩‍👩‍👧‍👦 🇺🇸 ✔️ and spaces      runs\t\t\ttabs\n\n\n\nnewlines  nbsp　ideo",
    "I'm, you're, they've, he'll, she'd, IT'S, WE'LL, O'Neil's \"HTTPServer\" CamelCaseWords 2024-12-08T10:00Z",
    "é ä 가 combining; math ∑∫√∞ ≠ ≤ ½ ² ³ Ⅻ ①; currency $€£¥₹ 100%",
    " leading space, trailing spaces   ",
    "▁marker▁ runs▁▁ x▁ ▁",
)


def _flat(encoded: Any) -> tuple[np.ndarray, np.ndarray]:
    """gigatoken's ragged batch as its ids end to end and each row's start, plus the end."""
    counts = awkward.to_numpy(awkward.num(encoded, axis=1)).astype(np.int64)
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return awkward.to_numpy(awkward.flatten(encoded, axis=1)), offsets


def _pipeline(tokenizer: Any) -> str:
    """The tokenizer's pipeline as tokenizer.json, without the truncation and padding a past call left in it."""
    backend = tokenizer.backend_tokenizer
    if backend.truncation is None and backend.padding is None:
        return backend.to_str()
    return json.dumps(json.loads(backend.to_str()) | {"truncation": None, "padding": None})


def _load_backend(tokenizer: Any, pipeline: str | None = None) -> Any | None:
    """gigatoken's encoder of the tokenizer's pipeline, or None when gigatoken is missing, cannot load it, or gives
    other ids than the tokenizer on a probe text."""
    if gigatoken is None:
        return None
    try:
        backend = gigatoken.Tokenizer.from_json(pipeline or _pipeline(tokenizer)).backend
    except Exception as error:  # a pipeline gigatoken does not support is not a defect of the tokenizer
        logger.debug("gigatoken cannot load %s: %s", tokenizer.name_or_path, error)
        return None
    ids, offsets = _flat(backend.encode_batch(list(PROBE_TEXTS), parallel=False))
    for index, text in enumerate(PROBE_TEXTS):
        expected = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        if ids[offsets[index] : offsets[index + 1]].tolist() != expected:
            logger.info("gigatoken diverges from %s on a probe text; encoding without it.", tokenizer.name_or_path)
            return None
    return backend


class NativeBatchEncoder:
    """``[tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]`` as ids end to end and row
    offsets: through gigatoken for each text the memoized encoder would split unchanged, the memoized encoder for the
    rest."""

    def __init__(self, tokenizer: Any, build_memoized: Callable[[], Any], key: str) -> None:
        self._tokenizer = tokenizer
        self._build_memoized = build_memoized
        self._key = key
        self._memoized = build_memoized()
        if key not in _BACKENDS:
            _BACKENDS[key] = _load_backend(tokenizer)
        self._backend = _BACKENDS[key]

    def __reduce__(self):
        return NativeBatchEncoder, (self._tokenizer, self._build_memoized, self._key)

    def __call__(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        if self._backend is None:
            return self._memoized_rows(texts)
        passes = self._memoized.passes_unchanged
        native = [index for index, text in enumerate(texts) if passes(text)]
        if len(native) == len(texts):
            return _flat(self._backend.encode_batch(list(texts), parallel=False))
        if not native:
            return self._memoized_rows(texts)
        ids, offsets = _flat(self._backend.encode_batch([texts[index] for index in native], parallel=False))
        rows: list[Any] = [None] * len(texts)
        for row, index in enumerate(native):
            rows[index] = ids[offsets[row] : offsets[row + 1]]
        for index, row in enumerate(rows):
            if row is None:
                rows[index] = np.asarray(self._memoized(texts[index]), dtype=ids.dtype)
        return _concatenated(rows)

    def _memoized_rows(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        return _concatenated([np.asarray(self._memoized(text), dtype=np.int64) for text in texts])


def _concatenated(rows: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum([len(row) for row in rows], out=offsets[1:])
    return (np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)), offsets


def native_batch_encoder_factory(tokenizer: Any) -> Callable[[], NativeBatchEncoder] | None:
    """What builds :class:`NativeBatchEncoder` for ``tokenizer``; None when it has no memoized encoder. Loads the
    gigatoken backend here, so map workers forked after this call share it; a worker that did not inherit it loads its
    own. Build the encoder in the process that encodes, so its memo starts empty and is never pickled."""
    build_memoized = raw_text_encoder_factory(tokenizer)
    if build_memoized is None:
        return None
    pipeline = _pipeline(tokenizer)
    key = hashlib.sha256(pipeline.encode()).hexdigest()
    if key not in _BACKENDS:
        _BACKENDS[key] = _load_backend(tokenizer, pipeline)
    return functools.partial(NativeBatchEncoder, tokenizer, build_memoized, key)
