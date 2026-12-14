"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
    warn_if_reply_misses_generation_prompt,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.native_bpe import native_batch_encoder_factory
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.token_alignment import ALIGNED_ROW_COLUMNS, tokenize_aligned_training_conversation
from halo.models.introspection.context_window import is_bounded_length

_INT32 = np.iinfo(np.int32)

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    encoded, _ = tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return encoded


def tokenize_aligned_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    teacher_tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
) -> dict[str, list[int] | np.ndarray]:
    """:func:`tokenize_training_row` plus the teacher's tokens of the same text and the groups aligning the two
    (:func:`~halo.data.token_alignment.tokenize_aligned_training_conversation`), as int32 arrays: ``datasets`` stores
    ``input_ids`` as int32 by its name alone and would store these as int64."""
    tokenized = tokenize_aligned_training_conversation(
        tokenizer,
        teacher_tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return tokenized | {name: np.asarray(tokenized[name], dtype=np.int32) for name in ALIGNED_ROW_COLUMNS}


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
    teacher_tokenizer: PreTrainedTokenizer | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed. A
    ``teacher_tokenizer`` adds the teacher's tokens of each training row and their alignment
    (:func:`tokenize_aligned_training_row`), the row dropped when either side is over ``max_length``."""
    if not add_generation_prompt:
        warn_if_reply_misses_generation_prompt(tokenizer)
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    if teacher_tokenizer is not None:
        none_example.update({name: np.zeros(1, dtype=np.int32) for name in ALIGNED_ROW_COLUMNS})
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    if teacher_tokenizer is None:
        tokenize_row = functools.partial(
            tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs
        )
    else:
        tokenize_row = functools.partial(
            tokenize_aligned_training_row,
            tokenizer=tokenizer,
            teacher_tokenizer=teacher_tokenizer,
            eos_token_ids=eos_token_ids,
            **knobs,
        )

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if max(len(tokenized["input_ids"]), len(tokenized.get("teacher_input_ids", ()))) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[list[Any]], pa.Table]:
    """Batched map over a raw-text (pretraining) column: per document its ids and a trailing EOS, so packing keeps
    boundaries, and the typed rejection row for an empty or missing text. ``truncate=False`` when packing leaves the
    overflow to the strategy (``bfd_split`` keeps it, ``bfd`` drops it). Returns an Arrow table typed as a per-row map
    of Python lists would be, so no row's ids pass through Python lists into the cache file."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    rejection = build_rejection_row()
    build_encoder = native_batch_encoder_factory(tokenizer)
    # Built in the process that encodes, so a map worker's memo starts empty and is never pickled.
    encoder = None

    def process_batch(texts: list[Any]) -> pa.Table:
        nonlocal encoder
        if build_encoder is None:
            return _rows_table(*_tokenizer_rows(tokenizer, texts), texts, cap, eos_id if add_eos else None, rejection)
        if encoder is None:
            encoder = build_encoder()
        return _rows_table(
            *encoder([text for text in texts if _encodable(text)]), texts, cap, eos_id if add_eos else None, rejection
        )

    return process_batch


def _encodable(text: Any) -> bool:
    return isinstance(text, str) and bool(text)


def _tokenizer_rows(tokenizer: PreTrainedTokenizer, texts: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    """The tokenizer's own ids of each encodable text, end to end, and the row offsets."""
    rows = [
        tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts if _encodable(text)
    ]
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum([len(row) for row in rows], out=offsets[1:])
    return np.fromiter((id_ for row in rows for id_ in row), dtype=np.int64, count=int(offsets[-1])), offsets


def _rows_table(
    ids: np.ndarray,
    offsets: np.ndarray,
    texts: list[Any],
    cap: int | None,
    eos_id: int | None,
    rejection: dict[str, list[int]],
) -> pa.Table:
    """The batch's rows from the encodable texts' ids: each cut to ``cap`` and closed by ``eos_id``, with the typed
    rejection row in place of each empty or missing text, typed as a per-row map of Python lists would be."""
    lengths = np.diff(offsets)
    if cap is not None and (lengths > cap).any():
        kept = np.minimum(lengths, cap)
        starts = np.repeat(offsets[:-1], kept)
        ids = ids[starts + np.arange(len(starts)) - np.repeat(np.cumsum(kept) - kept, kept)]
        lengths = kept
    ends = np.cumsum(lengths)
    values = ids.astype(np.int64)
    if eos_id is not None:
        values = np.insert(values, ends, eos_id)
        lengths = lengths + 1
        ends = np.cumsum(lengths)
    mask = np.ones(len(values), dtype=np.int8)
    rejected = [index for index, text in enumerate(texts) if not _encodable(text)]
    if rejected:
        # Before the k-th rejected row come the encodable rows ahead of it, rejected index minus k of them.
        before = np.asarray(rejected) - np.arange(len(rejected))
        at = np.concatenate([[0], ends])[before]
        width = len(rejection["input_ids"])
        values = np.insert(values, np.repeat(at, width), np.tile(rejection["input_ids"], len(rejected)))
        mask = np.insert(mask, np.repeat(at, width), np.tile(rejection["attention_mask"], len(rejected)))
        row_lengths = np.full(len(texts), width, dtype=np.int64)
        row_lengths[[index for index, text in enumerate(texts) if _encodable(text)]] = lengths
        lengths = row_lengths
    row_offsets = np.zeros(len(lengths) + 1, dtype=np.int32)
    np.cumsum(lengths, out=row_offsets[1:])
    # A per-row map stores ids as int32 whenever they fit, and the attention mask as int8.
    if not len(values) or (values.min() >= _INT32.min and values.max() <= _INT32.max):
        values = values.astype(np.int32)
    offsets_array = pa.array(row_offsets, type=pa.int32())
    return pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(offsets_array, pa.array(values)),
            "attention_mask": pa.ListArray.from_arrays(offsets_array, pa.array(mask)),
        }
    )
