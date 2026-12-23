# Alaitake

Alaitake is an independently developed, general-purpose foundation language model
implemented in C++.

## Status

**Stage 09 — Public API and SDK.**

The repository currently provides a buildable C++20/CMake baseline with:

- A dependency-free `Core` foundation: platform/build detection, logging,
  explicit status/error/result handling, and debug assertions.
- A CPU numerical foundation: typed tensors with owned contiguous storage,
  shape/stride/indexing validation, matrix/vector operations, and numerically
  stable `LogSumExp` and softmax.
- A training foundation: eager reverse-mode computational graph, model-oriented
  differentiable operations, gradient accumulation and zeroing, finite-difference
  gradient checks, AdamW with decoupled weight decay and serializable state,
  global-norm gradient clipping, and a warmup/cosine learning-rate scheduler.
- A tokenization foundation: byte-level BPE vocabulary and tokenizer with
  stable special tokens, deterministic training, serialization/loading, and the
  native `TokenizerTool` training/inspection utility.
- A configurable decoder-only Transformer model: owned deterministic-initialized
  parameters, token and learned positional embeddings, layer normalization,
  causal multi-head self-attention, ReLU/GELU feed-forward networks, residual
  pre-normalization blocks, output projection, logits, and optional softmax
  probabilities.
- A complete training pipeline: validated dataset preprocessing with required
  provenance/license/quality policies, tokenization-aware train/validation
  splitting and windowing, deterministic shuffled batching, cross-entropy loss
  over the actual model parameters, metrics logging, versioned checksummed
  checkpoints, exact training resumption, and checkpoint-to-model restoration.
- An independent inference Runtime (`AlaitakeRuntime`): loads trained
  checkpoints and tokenizers without `AlaitakeTraining`, executes the
  Transformer with a reusable key-value cache for incremental decoding, and
  provides configurable greedy/sampled generation (temperature, top-k, top-p,
  deterministic seed, stop tokens/EOS, context overflow policies, streaming
  token callback). It enforces checkpoint and planned-memory limits, reports
  planned memory and process RSS where available, includes offline int8 weight
  quantization analysis, and ships the native `RuntimeTool` inspect/generate/
  benchmark/quantize-study utility. See
  `Documentation/Runtime/InferenceRuntime.md`.
- A first trained proof-of-concept model, **Alaitake-0**: an 84,544-parameter
  decoder-only Transformer initialized from random parameters and trained on a
  deterministic, self-authored CC0-1.0 synthetic corpus. Validation loss fell
  from 5.9543 to 1.9301; evaluation through the restored checkpoint and
  inference forward path reached 63.79% top-1 next-token accuracy. Native
  `DatasetTool` and `PretrainingTool` utilities provide dataset generation,
  training, evaluation, and text generation. See
  `Documentation/Training/Alaitake-0.md` for measurements and limitations.
- Native C++ API and SDK libraries, versioned HTTP endpoints with SSE streaming,
  and a standalone `SdkExample`. See `Documentation/API/PublicAPI.md`.
- A diagnostic `Sandbox` executable.
- Automated tests registered with CTest.

The terminal CLI, Audio, and Evaluation subsystems remain future work. See
`Documentation/Development/Stages.md` for the roadmap.

Alaitake-0 is an architectural proof of concept, not a general-purpose
assistant.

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
- `Documentation/Decisions/0005-Training-Pipeline.md` — training pipeline decision
- `Documentation/Decisions/0006-First-Trained-Model.md` — first trained model decision
- `Documentation/Decisions/0007-Inference-Runtime.md` — inference runtime and KV-cache decision
- `Documentation/Training/Alaitake-0.md` — Alaitake-0 dataset, training results, and limitations
- `Documentation/Runtime/InferenceRuntime.md` — Runtime loading, generation, memory, quantization study, and validation
- `Experiments/Reports/Alaitake-0.md` — Alaitake-0 experiment report
- `Experiments/Reports/InferenceRuntime.md` — Runtime measurement and quantization study report
- `AGENTS.md` — development instructions

## License

See `LICENSE`.
