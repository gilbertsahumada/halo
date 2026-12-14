"""Raw text to the ids a BPE fast tokenizer's own call gives, without its per-call Rust pipeline: the text is normalized
and split in Python (a byte-level pipeline's Split in ``regex``, a SentencePiece-style one before its space-marker
runs), and each distinct piece goes through the tokenizer's BPE model once per process. Only a pipeline whose every
step is reproduced gets an encoder; a text it cannot prove goes through the tokenizer."""

import functools
import json
import logging
import re
import unicodedata
from collections.abc import Callable
from typing import Any

import regex
import tokenizers
from tokenizers import models
from transformers import PreTrainedTokenizerFast

# Split patterns whose ``regex`` split matches the tokenizer's own on every shared code point
# (tests/cpu/data/test_byte_level_bpe.py): Qwen2 to Qwen3's; gpt-oss's o200k, which Inkling 2 and Muse Spark and
# Glimmer share; Mistral Small 4's tekken, which Nemotron 3.5 shares.
_CHECKED_SPLIT_PATTERNS = frozenset(
    {
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
        r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    }
)
# The Unicode version whose assigned code points the check covered; a newer one may assign a letter the tokenizer's
# own regex tables do not know.
logger = logging.getLogger(__name__)

_CHECKED_UNICODE_VERSION = "15.0.0"
# The tokenizers release whose component state and BPE model the encoders were checked against; any other release
# keeps the tokenizer's own call.
_CHECKED_TOKENIZERS_VERSION = "0.23.1"
_IDS_PRESERVING_POST_PROCESSORS = frozenset({"ByteLevel", "TemplateProcessing"})
_ENCODE_METHODS = ("__call__", "_encode_plus", "encode", "tokenize")
# Distinct pieces held per process before the memo starts over.
_MEMO_LIMIT = 1 << 20
# SentencePiece's space marker, which a Replace normalizer puts for each space.
_MARKER = "\u2581"
_JOINED_MARKER = re.compile(f"[^{_MARKER}]{_MARKER}")
_BYTE_FALLBACK_TOKEN = re.compile(r"<0x[0-9A-Fa-f]{2}>$")
_SURROGATE = re.compile("[\ud800-\udfff]")


def _byte_level_table() -> dict[int, str]:
    """GPT-2's byte-to-character map, the one ``ByteLevel`` encodes each UTF-8 byte with, keyed by latin-1 char."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    shifted = [byte for byte in range(256) if byte not in printable]
    chars = {byte: chr(byte) for byte in printable} | {byte: chr(256 + i) for i, byte in enumerate(shifted)}
    return str.maketrans({chr(byte): char for byte, char in chars.items()})


_BYTE_LEVEL = _byte_level_table()


# Code points seen assigned at :data:`_CHECKED_UNICODE_VERSION`, so a text's chars are classed once per process.
_SHARED: set[str] = set()
_ASCII_BYTES = bytes(range(128))


def _holds_unshared(text: str) -> bool:
    """Whether ``text`` holds a code point ``regex`` and the tokenizer's regex engine may class differently: one
    unassigned at :data:`_CHECKED_UNICODE_VERSION`, or a surrogate."""
    # Every ASCII code point is assigned; dropping their bytes leaves the others' whole UTF-8 sequences.
    non_ascii = text.encode("utf-8", "surrogatepass").translate(None, _ASCII_BYTES).decode("utf-8", "surrogatepass")
    unseen = set(non_ascii).difference(_SHARED)
    if any(unicodedata.category(char) in ("Cn", "Cs") for char in unseen):
        return True
    _SHARED.update(unseen)
    return False


def _compile_split(pattern: str) -> regex.Pattern:
    return regex.compile(pattern)


def _split(split: regex.Pattern, text: str) -> list[str]:
    """``Split(behavior="isolated")``: each match and each run between matches, in order."""
    pieces = split.findall(text)
    if sum(map(len, pieces)) == len(text):
        return pieces
    pieces, end = [], 0
    for match in split.finditer(text):
        if match.start() > end:
            pieces.append(text[end : match.start()])
        pieces.append(match.group())
        end = match.end()
    if end < len(text):
        pieces.append(text[end:])
    return pieces


def _component(component: Any) -> dict | None:
    return None if component is None else json.loads(component.__getstate__())


def _plain_bpe_backend(tokenizer: Any) -> Any:
    """The backend of a fast tokenizer whose call is its backend's encode, through a dropout-free BPE and a
    post-processor that adds no id without special tokens; None for any other tokenizer."""
    if not issubclass(type(tokenizer), PreTrainedTokenizerFast) or getattr(tokenizer, "split_special_tokens", False):
        return None
    if any(getattr(type(tokenizer), name) is not getattr(PreTrainedTokenizerFast, name) for name in _ENCODE_METHODS):
        return None
    backend = tokenizer.backend_tokenizer
    if backend.encode_special_tokens or not isinstance(backend.model, models.BPE) or backend.model.dropout:
        return None
    post = _component(backend.post_processor)
    posts = post.get("processors", []) if post is not None and post["type"] == "Sequence" else [post]
    if any(step is not None and step["type"] not in _IDS_PRESERVING_POST_PROCESSORS for step in posts):
        return None
    return backend


def checked_split_pattern(tokenizer: Any) -> str | None:
    """The Split pattern of a tokenizer whose call is the backend's encode of NFC (or no normalizer), a checked Split,
    byte-level characters and a dropout-free BPE, what :class:`ByteLevelBpeEncoder` takes; None for any other
    tokenizer, or when this interpreter's Unicode tables are not the checked ones."""
    if unicodedata.unidata_version != _CHECKED_UNICODE_VERSION:
        return None
    backend = _plain_bpe_backend(tokenizer)
    if backend is None or _component(backend.normalizer) not in (None, {"type": "NFC"}):
        return None
    pre = _component(backend.pre_tokenizer)
    if pre is None or pre["type"] != "Sequence" or len(pre["pretokenizers"]) != 2:
        return None
    split, byte_level = pre["pretokenizers"]
    if split["type"] != "Split" or split["behavior"] != "Isolated" or split["invert"]:
        return None
    if byte_level != byte_level | {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}:
        return None
    pattern = split["pattern"].get("Regex")
    return pattern if pattern in _CHECKED_SPLIT_PATTERNS else None


class _MemoizedEncoder:
    """A tokenizer's ``tokenizer(text, add_special_tokens=False)["input_ids"]``: the text normalized and split as the
    tokenizer would, and each distinct piece through its BPE model once per process. A text holding an added token's
    content, or one the subclass cannot prove, is encoded by the tokenizer itself."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast) -> None:
        backend = tokenizer.backend_tokenizer
        self._tokenizer = tokenizer
        self._model = backend.model
        added = sorted({token.content for token in backend.get_added_tokens_decoder().values() if token.content})
        self._added = re.compile("|".join(map(re.escape, added))) if added else None
        self._memo: dict[str, list[int]] = {}

    def __call__(self, text: str) -> list[int]:
        normalized = self._normalized(text)
        if normalized is None:
            return self._encode_natively(text)
        if self._added is not None and (self._added.search(text) or self._added.search(normalized)):
            return self._encode_natively(text)
        memo = self._memo
        if len(memo) > _MEMO_LIMIT:
            memo.clear()
        ids = []
        for piece in self._split(normalized):
            piece_ids = memo.get(piece)
            if piece_ids is None:
                piece_ids = memo[piece] = [token.id for token in self._model.tokenize(self._model_input(piece))]
            ids += piece_ids
        return ids

    def passes_unchanged(self, text: str) -> bool:
        """Whether this encoder would split ``text`` itself, holding no added token's content, with no normalizer
        step beyond the pipeline's own text rewrite: the texts an encoder of the whole pipeline may take."""
        normalized = self._normalized(text)
        if normalized is None or not self._takes_normalized(text, normalized):
            return False
        return self._added is None or not (self._added.search(text) or self._added.search(normalized))

    def _takes_normalized(self, text: str, normalized: str) -> bool:
        return True

    def _normalized(self, text: str) -> str | None:
        raise NotImplementedError

    def _split(self, normalized: str) -> list[str]:
        raise NotImplementedError

    def _model_input(self, piece: str) -> str:
        return piece

    def _encode_natively(self, text: str) -> list[int]:
        return self._tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]


class ByteLevelBpeEncoder(_MemoizedEncoder):
    """The encoder of a tokenizer :func:`checked_split_pattern` passed. A text holding a code point outside the checked
    tables is encoded by the tokenizer itself."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast, pattern: str) -> None:
        super().__init__(tokenizer)
        self._pattern = pattern
        self._split_pattern = _compile_split(pattern)
        self._normalizer = tokenizer.backend_tokenizer.normalizer

    def __reduce__(self):
        return ByteLevelBpeEncoder, (self._tokenizer, self._pattern)

    def _normalized(self, text: str) -> str | None:
        if text.isascii():
            return text
        if _holds_unshared(text):
            return None
        # NFC of assigned code points is stable across Unicode versions, so a text NFC here is NFC to the tokenizer.
        if self._normalizer is not None and not unicodedata.is_normalized("NFC", text):
            return self._normalizer.normalize_str(text)
        return text

    def _takes_normalized(self, text: str, normalized: str) -> bool:
        return normalized is text

    def _split(self, normalized: str) -> list[str]:
        return _split(self._split_pattern, normalized)

    def _model_input(self, piece: str) -> str:
        return piece.encode().decode("latin-1").translate(_BYTE_LEVEL)


def checked_marker_joins(tokenizer: Any) -> str | None:
    """For a SentencePiece-style BPE tokenizer (Gemma's): its call is the backend's encode of the text with each space
    replaced by ``▁``, a no-op split on spaces, then a dropout-free BPE over the whole text, with no whole-word lookup
    and no subword affixes. Its BPE then gives the ids of the pieces the text splits into before each run of ``▁``,
    as long as no merge joins the char before a run to the run: every merged token is in the vocab, so a char that
    precedes a ``▁`` inside a vocab token is one a run is not split after. Returns those chars, what
    :class:`MarkerBpeEncoder` takes; None for any other tokenizer, or one whose vocab joins a byte-fallback token to
    a run."""
    backend = _plain_bpe_backend(tokenizer)
    if backend is None or _component(backend.normalizer) != {
        "type": "Replace",
        "pattern": {"String": " "},
        "content": _MARKER,
    }:
        return None
    pre = _component(backend.pre_tokenizer)
    if pre not in (
        None,
        {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False},
    ):
        return None
    model = backend.model
    if model.ignore_merges or model.continuing_subword_prefix or model.end_of_word_suffix:
        return None
    vocab = backend.get_vocab(with_added_tokens=False)
    if _MARKER not in vocab:
        return None
    joins = set()
    for token in vocab:
        for match in _JOINED_MARKER.finditer(token):
            if _BYTE_FALLBACK_TOKEN.search(token, 0, match.start() + 1):
                return None
            joins.add(match.group()[0])
    return "".join(sorted(joins))


class MarkerBpeEncoder(_MemoizedEncoder):
    """``tokenizer(text, add_special_tokens=False)["input_ids"]`` for a tokenizer :func:`checked_marker_joins` passed:
    each piece of the text, cut before every run of ``▁`` that does not follow a char of ``joins``, goes through the
    BPE model once per process. A text holding an added token's content or a surrogate is encoded by the tokenizer
    itself."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast, joins: str) -> None:
        super().__init__(tokenizer)
        self._joins = joins
        kept = f"[^{_MARKER}]*[{re.escape(joins)}]{_MARKER}+" if joins else None
        self._pieces = re.compile(f"{_MARKER}*(?:{kept})*[^{_MARKER}]*" if kept else f"{_MARKER}*[^{_MARKER}]*")

    def __reduce__(self):
        return MarkerBpeEncoder, (self._tokenizer, self._joins)

    def _normalized(self, text: str) -> str | None:
        if not text.isascii() and _SURROGATE.search(text):
            return None
        return text.replace(" ", _MARKER)

    def _split(self, normalized: str) -> list[str]:
        pieces = self._pieces.findall(normalized)
        if pieces and not pieces[-1]:
            pieces.pop()
        return pieces


def raw_text_encoder_factory(tokenizer: Any) -> Callable[[], Callable[[str], list[int]]] | None:
    """What builds the memoized encoder of ``tokenizer``'s raw-text call, for :func:`checked_split_pattern`'s byte-level
    pipelines and :func:`checked_marker_joins`' SentencePiece-style ones; None for any other tokenizer. Build the
    encoder in the process that encodes, so its memo starts empty and is never pickled."""
    if tokenizers.__version__ != _CHECKED_TOKENIZERS_VERSION:
        return None
    try:
        return _checked_encoder_factory(tokenizer)
    except Exception as error:  # a tokenizer whose components this release cannot read keeps its own call
        logger.debug("no memoized encoder for %s: %s", getattr(tokenizer, "name_or_path", tokenizer), error)
        return None


def _checked_encoder_factory(tokenizer: Any) -> Callable[[], Callable[[str], list[int]]] | None:
    pattern = checked_split_pattern(tokenizer)
    if pattern is not None:
        return functools.partial(ByteLevelBpeEncoder, tokenizer, pattern)
    joins = checked_marker_joins(tokenizer)
    if joins is not None:
        return functools.partial(MarkerBpeEncoder, tokenizer, joins)
    return None
