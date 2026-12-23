# Inference Runtime Experiment Report

Stage 08 introduces the independent `AlaitakeRuntime` library and native
`RuntimeTool` measurement utility. Full design, API behavior, and test coverage
are documented in `Documentation/Runtime/InferenceRuntime.md` and
`Documentation/Decisions/0007-Inference-Runtime.md`.

## Environment and Validation

- Date: 2026-12-23
- Platform: Linux x86-64
- Compiler: GCC 15.3.1
- Build: CMake Release and Debug, `-DALAITAKE_WARNINGS_AS_ERRORS=ON`
- Tests: all five CTest suites passed in both builds
  (`CoreTests`, `TrainingTests`, `TokenizationTests`, `ModelTests`,
  `RuntimeTests`).
- Artifact: Stage 07 Alaitake-0 checkpoint and tokenizer outside Git at
  `/tmp/opencode/alaitake-stage07/alaitake-0/`.

The Runtime library links only `AlaitakeModel` and `AlaitakeCore`; rebuild
verification confirmed no `AlaitakeTraining` dependency.

## Greedy Generation Equivalence

On the recorded Alaitake-0 checkpoint, `RuntimeTool generate` with greedy
decoding (`temperature=0`, no sampling) produced the same continuation as the
Stage 07 `PretrainingTool generate` path for the tested prompts. For example:

```text
Prompt: "Alaitake is "
Max new tokens: 24
Generated text (both tools, excluding prompt echo): predraws a simple map beside the old bridg
```

Prompt `"One morning, "` with 32 new tokens produced:

```text
reads a short book beside the old bridge.
The small model saves a carris
```

## Memory and Performance Measurement

`RuntimeTool benchmark` on Alaitake-0 with prompt `"One morning, "`, greedy
decoding, `--max-new-tokens 32`, `--runs 5`:

| Measurement | Value |
|---|---:|
| Checkpoint bytes | 1,016,511 |
| Parameter count | 84,544 |
| Parameter bytes | 338,176 |
| KV cache bytes | 49,152 |
| Estimated workspace bytes | 328,192 |
| Planned inference bytes | 715,520 |
| Checkpoint load time | 11.295 ms |
| Process RSS before load | 3.809 MiB |
| Process RSS after load | 5.246 MiB |
| Average generation time (32 tokens) | 4.214 ms |
| Generated tokens over 5 runs | 160 |
| Throughput | 7,593.24 tokens/s |
| Process RSS after runs | 5.621 MiB |
| Peak RSS | 6.102 MiB |

Generation used 32 model forward calls for 32 generated tokens because prompt
prefill is one cached forward and each token after the first is produced by a
one-token cached step; the final generated token needs no subsequent forward.

## Quantization Groundwork Study

`RuntimeTool quantize-study` applied offline symmetric per-row int8 quantization
to all 15 rank-2 parameter matrices, reconstructed them, installed the
reconstructed matrices in a fresh loaded model, and compared forward logits and
greedy generation against the original model:

| Measurement | Value |
|---|---:|
| Matrix tensors | 15 |
| Matrix elements | 82,944 |
| Original matrix bytes | 331,776 |
| Quantized matrix bytes | 92,800 |
| Matrix size ratio | 3.575x |
| Weight mean absolute error | 0.000353 |
| Weight relative Frobenius error | 0.006233 |
| Logit max absolute difference | 0.104109 |
| Logit mean absolute difference | 0.015045 |
| Logit relative Frobenius difference | 0.006837 |
| 32-token greedy output match | yes |

This is an offline study only. Active Runtime inference remains Float32/Float64,
and the single prompt match is not evidence of broad quality preservation.

## CPU Optimization Investigation

- Cached decoding avoids recomputing prefix attention and is the primary Stage
  08 performance mechanism.
- The current model path uses portable scalar loops; matrix multiplication,
  attention, and transient tensor allocations dominate remaining cost.
- Promising next steps are blocked/SIMD-friendly matrix kernels, reusable
  inference buffers, multithreading over independent rows/heads, and optional
  int8 kernels with int32 accumulation. No external BLAS, GPU runtime, or
  quantized inference backend was added or claimed.

## Limitations

- Alaitake-0's synthetic-corpus quality limitations remain visible in Runtime
  output.
- ARM64/Termux execution and ASan/UBSan instrumentation were not verified in
  this environment.
- `Runtime/Serving`, public API/SDK, HTTP, and terminal UI remain later stages.
