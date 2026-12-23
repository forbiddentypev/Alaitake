# 0007 — Independent Inference Runtime and Key-Value Cache

- Status: Accepted
- Date: 2026-12-23
- Development stage: 08 — Inference Runtime

## Context

Stage 08 requires an inference runtime that loads trained Alaitake checkpoints
without depending on the training subsystem, executes the model with key-value
caching, generates text with configurable decoding and stopping, manages context
and memory limits, and can be measured on CPU. The model must remain independent
of Runtime and the Runtime must share the same Transformer definition used for
training.

Alaitake-0 is a small Float32 model, but the implementation must scale to future
model variants through centralized configuration and remain portable to Linux
x86-64, Linux ARM64, and Android ARM64.

## Decision

### Shared Model Cached Forward

- Key/value caching lives in `Model/Inference/KeyValueCache` because cached
  attention is part of the Transformer computation, not an application concern.
- `MultiHeadAttention`, `TransformerBlock`, `TransformerStack`,
  `PositionalEmbeddings`, and `AlaitakeModel` gain explicit cached/incremental
  forward APIs. Cached execution reuses the same parameter tensors and math as
  full forward, with absolute position offsets for appended tokens.
- Cache position advances only after a successful full cached forward. The
  cache owns per-layer `{capacity, embeddingDimension}` key/value tensors in the
  model data type and can be reset/reused.
- Correctness is enforced by a test comparing chunked cached logits with a full
  `AlaitakeModel::Forward` pass.

### Independent Runtime Model Loader

- `Runtime/ModelLoader` parses and validates the checkpoint format itself:
  checksum, magic/version, configuration, canonical parameter layouts, finite
  values, structural AdamW state, and no trailing bytes. It does not link
  `AlaitakeTraining`.
- Canonical parameter shapes are shared through
  `Model/Parameters/ParameterLayout` so training checkpoint serialization and
  runtime validation stay aligned without sharing training code.
- The loader restores parameters into an independently constructed
  `AlaitakeModel`, then validates tokenizer vocabulary size against the model.
- Runtime memory limits are checked against an explicit plan (parameters,
  key-value cache, and conservative workspace estimate) before allocating model
  parameters. Checkpoint file bytes are separately bounded.

### Runtime Ownership and Generation Policy

- `InferenceEngine` owns a loaded model, tokenizer, limits, and memory plan. It
  exposes encode/decode, full forward, and generation entry points; it is not an
  application CLI or HTTP server.
- Generation is implemented in `Runtime/Generation`, separate from Transformer
  code. It performs prompt prefill and one-token cached steps, supports greedy
  decoding (`temperature == 0`) and deterministic SplitMix64-sampled decoding
  with temperature/top-k/top-p, and enforces EOS/custom stop tokens, maximum
  length, context overflow policy, and a streaming token callback.
- `GenerationResult` reports the stop reason and final context/forward counts
  rather than hiding termination behavior.

### Quantization Groundwork and CPU Measurement

- `Runtime/Quantization` implements offline symmetric per-row int8
  quantization/dequantization and reconstruction error measurement for
  parameter matrices. It does not replace the active inference representation,
  so model compatibility is preserved while collecting real storage/quality
  tradeoff data.
- `Runtime/Memory` reports exact model/cache sizes, a workspace estimate, and
  process RSS when available. `Tools/RuntimeTool` provides native inspect,
  generate, benchmark, and quantize-study commands built on Runtime interfaces.
- CPU execution remains portable scalar C++ with no new third-party dependency.
  Optimization and quantized kernels are investigated and documented as future
  work rather than claimed as implemented acceleration.

## Consequences

- The Runtime can load and run Alaitake-0 without the training library and
  reproduces the Stage 07 greedy generation path while adding serving-ready
  generation controls, memory accounting, and incremental decoding.
- Checkpoint format parsing exists in both training and runtime loader with
  shared canonical parameter layout; future checkpoint format versions must
  update both paths and their tests.
- Runtime remains single-sequence and scalar CPU for Stage 08. Quantization is
  an offline study until an int8 inference kernel and model-quality evaluation
  are implemented.
- Public API/SDK and HTTP serving remain Stage 09 work; the terminal
  application remains Stage 10 work.
