# Alaitake

Alaitake is an independently developed, general-purpose foundation language model
implemented in C++.

## Status

**Stage 05 — Core Model Architecture.**

The repository currently provides a buildable C++20/CMake baseline with:

- A dependency-free `Core` foundation: platform/build detection, logging,
  explicit status/error/result handling, and debug assertions.
- A CPU numerical foundation: typed tensors with owned contiguous storage,
  shape/stride/indexing validation, matrix/vector operations, and numerically
  stable `LogSumExp` and softmax.
- A training foundation: eager reverse-mode computational graph, gradient
  accumulation and zeroing, finite-difference gradient checks, AdamW with
  decoupled weight decay, global-norm gradient clipping, and a warmup/cosine
  learning-rate scheduler.
- A tokenization foundation: byte-level BPE vocabulary and tokenizer with
  stable special tokens, deterministic training, serialization/loading, and the
  native `TokenizerTool` training/inspection utility.
- A configurable decoder-only Transformer model: owned deterministic-initialized
  parameters, token and learned positional embeddings, layer normalization,
  causal multi-head self-attention, ReLU/GELU feed-forward networks, residual
  pre-normalization blocks, output projection, logits, and optional softmax
  probabilities.
- A diagnostic `Sandbox` executable.
- Automated tests registered with CTest.

The full Training pipeline (data loading, batching, loss, checkpointing),
Runtime, API, CLI, SDK, Audio, and Evaluation subsystems are not implemented yet.
See `Documentation/Development/Stages.md` for the roadmap.

## Build and Run

```bash
cmake -S . -B build
cmake --build build -j
./build/bin/Sandbox
ctest --test-dir build --output-on-failure
```

See `Documentation/Development/Build.md` for build options, platform notes, and the
dependency policy.

## Documentation

- `Documentation/Architecture.md` — system architecture
- `Documentation/Development/Stages.md` — development stages
- `Documentation/Development/Build.md` — build and development procedures
- `Documentation/Decisions/0001-Numerical-Computing-Foundation.md` — numerical foundation decision
- `Documentation/Decisions/0002-Automatic-Differentiation-and-Optimization.md` — training foundation decision
- `Documentation/Decisions/0003-Tokenization-and-Vocabulary.md` — tokenization foundation decision
- `Documentation/Decisions/0004-Model-Architecture.md` — core model architecture decision
- `AGENTS.md` — development instructions

## License

See `LICENSE`.
