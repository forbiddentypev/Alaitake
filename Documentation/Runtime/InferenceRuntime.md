# Inference Runtime (Stage 08)

The Stage 08 Runtime is the native C++ execution environment for trained
Alaitake models. It loads checkpoints and tokenizers independently of the
training pipeline, prepares inputs, executes the model, manages the context
window and key-value cache, and performs configurable autoregressive generation.

The Runtime library is `AlaitakeRuntime` (built at `build/lib/`). It links
against `AlaitakeModel` and `AlaitakeCore`; it does not link against or include
`AlaitakeTraining`.

## Components

| Component | Location | Responsibility |
|---|---|---|
| Core types | `Runtime/Core/` | Runtime limits, loaded model metadata, generation options/results, stop reasons, and option validation. |
| ModelLoader | `Runtime/ModelLoader/` | Independent checkpoint parsing/validation and parameter restoration; tokenizer loading with vocabulary compatibility checks. |
| Inference | `Runtime/Inference/` | Loaded inference session owning the model and tokenizer, encoding/decoding, full-sequence forward, and generation entry points. |
| Generation | `Runtime/Generation/` | Prefill plus cached autoregressive decoding, greedy and sampled token selection, stop conditions, context overflow policy, and streaming callback. |
| Memory | `Runtime/Memory/` | Exact parameter and key-value cache sizing, conservative workspace estimate, memory limits, and process RSS/peak-RSS reporting where `/proc` is available. |
| Quantization | `Runtime/Quantization/` | Offline symmetric int8 per-row weight quantization/reconstruction and error measurement used for the Stage 08 quantization investigation. |
| Serving | `Runtime/Serving/` | Reserved for later service integration; Stage 08 does not expose a network service. The public API/HTTP layer is Stage 09. |

## Model Loading

`RuntimeModelLoader::LoadCheckpoint(path, limits)` parses the versioned
checkpoint binary format independently:

1. Enforce the configured checkpoint file size limit.
2. Verify the trailing FNV-1a checksum over the complete payload.
3. Validate magic, version, and model configuration (dimensions, floating
   data type, learned absolute positional encoding, ReLU/GELU activation).
4. Compute the planned inference memory before allocating model parameters.
5. Validate parameter count, tensor types/shapes, and finite values against the
   canonical `Model/Parameters/ParameterLayout` shapes.
6. Validate the serialized AdamW state structurally (types, shapes, finite and
   non-negative moments, step bounds) without retaining optimizer state.
7. Reject truncated payloads, unexpected trailing bytes, unsupported types, and
   invalid configurations.
8. Construct an independent `AlaitakeModel` and move the restored parameter
   tensors into its owned storage.

`RuntimeModelLoader::LoadTokenizer(path, config)` loads a tokenizer artifact and
rejects a tokenizer whose vocabulary size differs from the model configuration.

On the recorded Alaitake-0 checkpoint (`1,016,511` bytes), independent loading
restores all `84,544` Float32 parameters (`338,176` parameter bytes) with no
training library dependency.

## Inference and Key-Value Cache

`Model/Inference/KeyValueCache` owns per-layer key/value storage of shape
`{capacity, embeddingDimension}`. The cache has a single-sequence API and can
be reset and reused without reallocating storage.

Incremental execution is implemented in the model itself:

- `PositionalEmbeddings::Apply(embeddings, positionOffset)` supports absolute
  positions after a cached prefix.
- `MultiHeadAttention::ForwardWithCache` appends projected keys/values to the
  cache and attends only to valid causal positions `0..currentPosition`.
- `TransformerBlock::ForwardWithCache`, `TransformerStack::ForwardWithCache`,
  and `AlaitakeModel::ForwardWithCache` propagate the cached hidden state and
  advance the cache position only after a successful forward pass.
- Cached decoding reuses the same Transformer math as `AlaitakeModel::Forward`;
  the Runtime does not duplicate the model architecture.

`RuntimeTests` verifies that chunked cached forward passes over a sequence
produce logits matching a full `AlaitakeModel::Forward` pass within `1e-12` in
Float64, and that resetting/reusing a cache reproduces identical logits.
Generation uses cached forward for prefill and one-token incremental steps.

## Generation

`InferenceEngine::Generate` encodes a prompt and delegates to
`GenerateTokens`; `GenerateTokens` runs `GenerateText` over a loaded model and
tokenizer. `GenerationOptions` exposes:

| Option | Default | Behavior |
|---|---|---|
| `maxNewTokens` | `40` | Maximum newly generated tokens, also bounded by `RuntimeLimits::maximumNewTokens`. |
| `temperature` | `0.0` | `0` selects deterministic greedy decoding; positive values sample with `softmax(logit / temperature)`. |
| `topK` | `0` | `0` disables top-k filtering; otherwise restricts sampling to the highest-scoring `topK` candidates. |
| `topP` | `1.0` | Nucleus sampling threshold in `(0, 1]`; `1.0` disables top-p filtering. |
| `seed` | `20261223` | Seed for the deterministic SplitMix64 sampling stream. |
| `stopOnEndOfSequence` | `true` | Stop when the tokenizer `<eos>` token is selected. |
| `allowSpecialTokens` | `false` | Permit non-stop special tokens as candidates. Stopping special tokens remain candidates. |
| `stopTokenIds` | empty | Additional token IDs that stop generation before being appended to output. |
| `contextOverflow` | `TruncateOldest` | Either reject an overlong prompt or keep the trailing context that leaves room for `maxNewTokens`. |

Token ties resolve toward the lower token ID. Non-finite logits and invalid
options/tokens return explicit errors. `GenerationResult` reports effective
prompt token IDs, generated token IDs and decoded text, stop reason
(`end-of-sequence`, `stop-token`, `maximum-length`, or `context-limit`), the
optional stop token, final context length, and model forward call count.
`TokenCallback` receives each non-stopping generated token and its decoded piece
for streaming consumers; a callback failure aborts generation.

The context window is the KV-cache capacity. Generation pre-fills prompt tokens
and appends generated tokens until the requested length, a stop condition, or
cache capacity is reached. A prompt that fills the context yields a
`context-limit` stop with no generated tokens.

## Limits and Memory Measurement

`RuntimeLimits` bounds checkpoint bytes, planned inference memory bytes, and
maximum new tokens per request. `PlanInferenceMemory` computes:

- Exact parameter storage bytes from the model configuration and parameter
  layout.
- Exact key/value cache bytes for all layers at `contextLength`.
- A conservative workspace estimate for transient prefill activations and
  attention weight storage.

The plan is rejected with `OutOfMemory` if its total exceeds
`maximumMemoryBytes`; checkpoint loading applies this check before allocating
model parameters. `QueryProcessMemoryUsage()` reads `/proc/self/status`
(`VmRSS`/`VmHWM`) on Linux/Android and otherwise reports availability `false`.

## Native Utility

`Tools/RuntimeTool.cpp` builds `build/bin/RuntimeTool`, a native validation and
measurement tool over the public Runtime interfaces:

```bash
./build/bin/RuntimeTool inspect --checkpoint model.ckpt --tokenizer tokenizer.ala
./build/bin/RuntimeTool generate --checkpoint model.ckpt --tokenizer tokenizer.ala \
  --prompt "Alaitake is " --max-new-tokens 24 --temperature 0
./build/bin/RuntimeTool benchmark --checkpoint model.ckpt --tokenizer tokenizer.ala \
  --prompt "One morning, " --max-new-tokens 32 --temperature 0 --runs 5
./build/bin/RuntimeTool quantize-study --checkpoint model.ckpt \
  --tokenizer tokenizer.ala --prompt "One morning, " --max-new-tokens 32 \
  --temperature 0
```

Generation options include `--top-k`, `--top-p`, `--seed`,
`--stop-token-id` (repeatable), `--no-stop-on-eos`,
`--allow-special-tokens`, `--context-policy reject|truncate`, `--samples`,
`--checkpoint-limit-mb`, and `--memory-limit-mb`. Run
`./build/bin/RuntimeTool --help` for the complete list.

## Validation Results

Strict Release and Debug builds with `-DALAITAKE_WARNINGS_AS_ERRORS=ON` passed
all five CTest suites (`CoreTests`, `TrainingTests`, `TokenizationTests`,
`ModelTests`, `RuntimeTests`). `RuntimeTests` covers:

- Cached forward equivalence with full forward, cache reuse/reset, overflow,
  batch/type validation, and cache memory size.
- Independent checkpoint restoration, byte-exact forward equivalence with the
  original model, corruption/truncation/trailing-byte rejection, memory/file
  limits, invalid config rejection, and tokenizer vocabulary validation.
- Greedy ties, top-k, top-p, deterministic seeded sampling, invalid sampling
  parameters, and non-finite logits.
- Cached greedy generation matching repeated full-sequence argmax, streaming
  callback behavior and cancellation, EOS and custom stop tokens, context-full
  and context-limit behavior, overlong prompt truncation/rejection, option and
  token validation, and deterministic sampled generation.
- Memory planning and process memory query behavior.
- Symmetric int8 quantization/reconstruction, error statistics, zero rows, and
  invalid input rejection.

Measured on the recorded Alaitake-0 checkpoint (`/tmp/opencode/alaitake-stage07/alaitake-0/`,
outside Git) with Linux x86-64, GCC `15.3.1`, Release build, 2026-12-23:

```text
RuntimeTool benchmark --prompt "One morning, " --max-new-tokens 32 --temperature 0 --runs 5
checkpoint_bytes=1016511
parameter_count=84544
parameter_bytes=338176
key_value_cache_bytes=49152
workspace_bytes_estimate=328192
total_plan_bytes=715520
load_time_ms=11.295
process_rss_before_load_mib=3.809
process_rss_after_load_mib=5.246
average_generation_time_ms=4.214
generated_tokens=160 over 5 runs (32 per run)
throughput_tokens_per_second=7593.240
process_rss_after_runs_mib=5.621
peak_rss_mib=6.102
```

Greedy Runtime output matches the Stage 07 tool on the same checkpoint. For
example, prompt `Alaitake is ` with 24 new tokens produces
`predraws a simple map beside the old bridg` in both `RuntimeTool` and
`PretrainingTool` (the Stage 07 tool also echoes the prompt in its output).

### Quantization and CPU Optimization Investigation

`Runtime/Quantization/Int8WeightQuantization` implements offline symmetric
per-row signed int8 quantization with double scales, dequantization, and
absolute/relative reconstruction error measurement. It is analysis groundwork
only: active inference still uses the original Float32/Float64 model tensors, so
the original representation remains compatible.

`RuntimeTool quantize-study` quantized and reconstructed all 15 rank-2
parameter matrices of Alaitake-0 (`82,944` matrix elements), replaced them with
reconstructed values in a copy of the loaded model, and measured weight/logit
drift and greedy generation:

```text
original_matrix_bytes=331776
quantized_matrix_bytes=92800
matrix_size_ratio=3.575172
weight_mean_absolute_error=0.000353
weight_relative_frobenius_error=0.006233
logit_max_absolute_difference=0.104109
logit_mean_absolute_difference=0.015045
logit_relative_frobenius_difference=0.006837
generated_tokens_match=yes (32 tokens, prompt "One morning, ")
```

The 3.58x matrix storage reduction is offset by nonzero logit drift, and this
single small-model prompt is not a quality benchmark. Biases, normalization
parameters, embeddings, and the output projection remain in floating point in
the study; an actual int8 kernel and larger-model quality evaluation are future
work.

CPU execution investigation findings:

- The Runtime baseline is portable CPU code with CMake Release optimization;
  no GPU or third-party numerical library is required.
- Current bottlenecks are scalar reference loops in Model operations,
  especially matrix multiplication and attention, plus per-call tensor/vector
  allocations. Cached decoding avoids recomputing prefix attention, which is
  demonstrated by the 32 forward calls for 32 new tokens in Alaitake-0
  generation.
- Planned optimization work: cache-friendly/blocked or SIMD-friendly matrix
  kernels, reusable inference buffers, multithreading of independent output
  rows/heads, and optional int8 quantized kernels with int32 accumulators.
  Optional BLAS/GPU backends require a separate dependency decision and must
  preserve the CPU fallback. No such backend is claimed or enabled here.

## Known Limitations

- Alaitake-0 is an 84k-parameter proof of concept trained on a synthetic corpus;
  Runtime outputs inherit its malformed words and limited generalization.
- The Runtime is single-sequence, CPU-only, and uses scalar reference model
  operations.
- Quantized execution is an offline analysis module, not an active inference
  backend; only rank-2 parameter matrices are quantized in the study.
- ARM64/Android Termux execution and ASan/UBSan runs were not verified in this
  environment; Linux x86-64 was verified.
- The Stage 09 public API and SDK are documented in
  `Documentation/API/PublicAPI.md`. The terminal CLI remains Stage 10 work.
