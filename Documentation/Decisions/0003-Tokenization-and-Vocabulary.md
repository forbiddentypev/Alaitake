# 0003 — Tokenization and Vocabulary

- Status: Accepted
- Date: 2026-12-23
- Development stage: 04 — Tokenization and Vocabulary

## Context

Stage 04 requires an independent text-processing foundation that works without
third-party tokenizer libraries or Unicode data packages. It must:

- Represent a vocabulary with token-to-ID and ID-to-token mappings.
- Support a real tokenizer algorithm rather than a fixed lookup table.
- Encode and decode multilingual text, punctuation, and arbitrary byte sequences.
- Define special-token behavior consistently, including unknown bytes.
- Generate, save, and load vocabulary/tokenizer artifacts deterministically.
- Provide training and inspection tools implemented in native C++.

The initial model architecture is not implemented yet, so the tokenization
foundation must not depend on embeddings, Transformer components, or Runtime code.

## Decision

Tokenization is implemented in `Model/Tokenization/` as part of the
`AlaitakeModel` static library. The four components follow the architectural
boundaries in `Documentation/Architecture.md`:

- `Vocabulary` owns only token mappings, special-token roles, and vocabulary
  serialization. It has no dependency on the tokenization algorithm.
- `Encoding` owns the byte-level BPE encoder and special-token parsing rules.
- `Decoding` reconstructs bytes from token IDs and applies special-token decoding
  policy.
- `Tokenizer` coordinates the components, deterministic BPE training, and
  tokenizer artifact serialization.

### Vocabulary

- Token IDs are contiguous 32-bit unsigned integers starting at zero.
- Four special tokens occupy stable IDs and default texts:
  - `pad`: id 0, `<pad>`
  - `bos`: id 1, `<bos>`
  - `eos`: id 2, `<eos>`
  - `unk`: id 3, `<unk>`
- Regular token texts are non-empty, unique byte strings. This permits single
  bytes such as NUL and arbitrary learned byte sequences while rejecting
  duplicate mappings.
- The vocabulary is serialized as a versioned line-oriented text format with a
  magic header, explicit special-token declarations, declared size, and hex
  encoded token bytes. Hex encoding keeps control bytes, newlines, and arbitrary
  binary token contents inspectable and lossless.
- Loading validates the header, special-token roles, contiguous IDs, token
  kinds, hex encoding, uniqueness, and trailing data. Malformed content returns
  `InvalidArgument`; file access errors return `IoFailure`.

### Byte-Level BPE Tokenizer

Byte-level BPE was selected because it requires no Unicode category tables,
normalization database, or third-party dependency while covering every UTF-8
language and arbitrary input bytes.

- The base vocabulary is the four special tokens plus one token for each of the
  256 possible byte values, for 260 entries total.
- Training starts with every corpus byte as its base byte token. It counts
  adjacent pairs, selects the highest-frequency pair, and processes rules in
  learned order. Ties are broken deterministically by the numeric
  `(leftId, rightId)` pair. Only pairs meeting `minimumPairFrequency` (at least
  two) and not already learned are considered.
- A merge's token bytes are the concatenation of its input tokens. If that byte
  sequence already exists in the vocabulary, the merge reuses its token ID;
  otherwise a new regular token is appended. The requested vocabulary size is a
  target: training stops early when no eligible pair remains.
- Merge rules are validated before use: IDs must exist, inputs/results cannot be
  special tokens, inputs must already be available at that merge rank, the
  output bytes must equal the concatenated input bytes, and duplicate pairs are
  rejected.
- Encoding maps each byte to its byte token (or `<unk>` when that byte has no
  vocabulary token), then repeatedly applies the lowest-rank merge pair present
  in the segment, merging all its occurrences until no known pair remains.
- Input bytes are preserved without Unicode normalization. This guarantees
  byte-exact round trips for multilingual text, punctuation, whitespace, and
  arbitrary byte sequences.
- Special token text in input is treated as ordinary bytes by default. Callers
  may enable special-token parsing, which recognizes special tokens as atomic
  IDs using longest-match scanning and never lets merges cross a special-token
  boundary. Callers may also request automatic BOS/EOS insertion.
- Decoding skips special tokens by default, including `<unk>`, and can include
  their literal token text when requested. IDs outside the vocabulary return
  `NotFound`. Regular token bytes are emitted unchanged; decoding arbitrary
  token sequences is byte-level and does not enforce UTF-8 validity.

### Tokenizer Artifacts and Tools

- `Tokenizer::Save`/`Tokenizer::Load` serialize the vocabulary payload and the
  ordered merge list in one versioned file. Loading revalidates the vocabulary,
  merge count, and all merge rules.
- `Tools/TokenizerTool.cpp` provides the native C++ `TokenizerTool` executable:
  - `train` reads a corpus, trains BPE, and saves a tokenizer artifact.
  - `inspect` prints vocabulary specials, entries, and ordered merges with escaped
    token bytes.
  - `encode` and `decode` provide manual inspection of token IDs and byte output.
- Automated tests in `Tests/Tokenization/TokenizationTests.cpp` cover mappings,
  errors, serialization, multilingual/punctuation/raw-byte round trips, merge
  priority, special-token behavior, unknown bytes, malformed artifacts,
  deterministic training, and save/load round trips.

## Limitations

- The trainer recounts pairs on each merge; it is deterministic and suitable for
  the initial tooling stage, but not optimized for very large corpora.
- There is no regex/word pre-tokenization, Unicode normalization, vocabulary
  pruning by frequency after training, or compressed artifact format.
- Parsing special-token text is opt-in so ordinary text containing sequences such
  as `<eos>` remains lossless unless the caller requests special-token handling.
- Model configuration and token embeddings consume this vocabulary in Stage 05.

## Consequences

- Alaitake owns its complete text processing stack with no third-party
  tokenization dependency.
- The vocabulary format is independent of the BPE algorithm and can be reused by
  future tokenizers while keeping special-token IDs stable.
- Later stages can build embeddings, tokenizer-aware data pipelines, and runtime
  tokenization on stable token IDs and round-trip-safe artifacts.
