# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: none
- Team lead: @gilbertsahumada
- Branch of the public fork that holds the final code: opt-nemotron

[Competition writeup](https://huggingface.co/spaces/gilbertsahumada/halo-cpu-bake)

## What changed and why

Two exact changes to the raw-text bake. **Encoder:** `halo/data/pipeline/native_bpe.py` encodes raw text through
gigatoken 0.9.0's Rust BPE, which the Halo 1.3.0 image already installs (the [gigatoken](https://github.com/marcelroed/gigatoken) extra); nothing is added,
compiled or committed. The row keeps `tokenizer_backend: hf`: the encoder is built inside the clock from the loaded HF
tokenizer's own pipeline and used only after it gives the tokenizer's ids on probe texts. **Equivalence guards:** only
pipelines `halo/data/pipeline/byte_level_bpe.py` proves qualify (byte-level split patterns checked on every Unicode 15.0
assigned code point and enabled only on unicodedata 15.0.0; Gemma 4's marker BPE), only on tokenizers 0.23.1. **Exact
fallback:** a text with an added token or a surrogate, and for byte-level pipelines also an unassigned code point or a
non-NFC sequence, goes to the memoized encoder or the tokenizer's own call, as does every text when gigatoken is missing
or a probe differs. **Bake:** a local parquet input is read directly with pyarrow (in the data-processing bake, while
the tokenizer loads, inside the clock), and one fork pool encodes, packs and writes the saved dataset's Arrow shards in
place (up to one per worker), replacing the datasets map, filter, pack map and `save_to_disk` copy; the tokenize-only
path uses the same pool. **Disclosure:** this replaces the HF tokenizer's encoder and the datasets map for these bakes;
token ids, rows, order and types are bit-identical, and the kit's `inputs` and `batch_digests` checks pass on every
repeat. The saved `state.json` and `dataset_info.json` are written by Halo, without the parquet builder's provenance
fields.

## Result

rows per second over the whole pinned sample, 16 map workers pinned
to 16 CPUs, base 3,421.5 and head 29,859.7 rows/s, a gain of 8.727
(+772.7%), outside the kit's 3.8% noise margin, 5 interleaved
repeats per side, on 16 pinned vCPU of a 32 vCPU AMD EPYC 7R13 host (Hugging Face Jobs `cpu-performance`), base
`d1828363`, every check of the kit passed on every repeat.

- whole sample: 3,421.5 -> 29,859.7 rows/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

CPU only, no GPU. The A/B was `compare.py run nemotron-3.5-lightning-data-processing-cpu16 --base d1828363 --repeats 5`.

## What it builds on

Nothing outside Halo 1.3.0's own installed dependencies (`gigatoken` extra, `tokenizers`, `regex`, `transformers`,
`datasets`, `pyarrow`, NumPy).

## Limits

Correctness rests on gigatoken agreeing with the HF tokenizer on the texts the guard admits (fuzzed on all eight pinned
tokenizers, 0 mismatches), on the `regex` module agreeing with the tokenizer's Split (checked by
`tests/cpu/data/test_byte_level_bpe.py`, also on the image's regex 2026.5.9) and on the pinned tokenizer files.
Nothing is cached across launches. The bake uses the fork start method (the judged Linux image). Measured on Hugging Face
Jobs, not on the judges' host. The same change is handed in for opt-gemma, opt-gpt-oss, opt-hf, opt-inkling, opt-meta,
opt-mistral, opt-nemotron, one branch each.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @gilbertsahumada, 2026-12-01
