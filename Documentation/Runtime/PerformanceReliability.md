# Stage 11 performance and reliability

## Runtime changes

Autoregressive generation projects only the last hidden position into
vocabulary logits. Full forward and cached forward still return all positions.
The output projection traverses contiguous weight rows while accumulating in
double precision. The request cache is sized to the prompt and requested
generation length, capped at the model context length. The memory plan remains
a conservative maximum for a full-context request and includes the projection
workspace.

Checkpoint saves now preserve the destination if the final rename fails.
Replacement uses the platform's filesystem rename behavior. On a platform
that cannot rename over an existing file, saving over that file fails and the
previous checkpoint remains intact.

## Compact inference files

Export to a new file using the original checkpoint. Existing files are not
overwritten.

```bash
./build/bin/RuntimeTool quantize-export --checkpoint model.ckpt --output model.q8
./build/bin/RuntimeTool generate --checkpoint model.q8 --tokenizer tokenizer.ala \
  --prompt "One morning, " --max-new-tokens 32
```

The version 1 file contains a little-endian model configuration, global step,
rank-2 matrices with signed int8 values and per-row float64 scales, and
unquantized values for other tensors. A payload checksum and length validation
detect incomplete or changed files. The matching tokenizer is still required.
The runtime accepts both training checkpoints and compact files.

Loading reconstructs floating tensors. This format reduces disk storage and
transfer size, but currently provides no int8 computation or reduction in
resident parameter storage. It is inference-only and cannot resume training.

## Reproducible measurements

Use a Release build, record the CPU, compiler, operating system, checkpoint
hash, tokenizer hash, and options. Run the same commands separately on each
physical x86-64 and ARM64 target. On Android, record the device and Termux
environment. Do not compare emulated timings with native timings.

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
./build-release/bin/RuntimeTool benchmark --checkpoint model.ckpt \
  --tokenizer tokenizer.ala --prompt "One morning, " \
  --max-new-tokens 32 --temperature 0 --warmup 3 --runs 100
./build-release/bin/RuntimeTool benchmark --checkpoint model.q8 \
  --tokenizer tokenizer.ala --prompt "One morning, " \
  --max-new-tokens 32 --temperature 0 --warmup 3 --runs 100
./build-release/bin/RuntimeTool quantize-study --checkpoint model.ckpt \
  --tokenizer tokenizer.ala --prompt "One morning, " \
  --max-new-tokens 32 --temperature 0
./build-release/bin/TrainingInvestigation profile model.ckpt
```

The benchmark reports load time, planned memory, process RSS where available,
per-run latency, median, p95, and token throughput. Warmup runs are excluded.
The quantization study reports weight and logit drift and compares generated
tokens and text. Repeat with multiple held-out prompts and representative
models before using quantization for a quality-sensitive deployment. Training
profiling measures three forward/backward/optimizer steps on a restored model
in memory and does not save changes.

## Validation

Automated tests cover full versus last-position projection, both floating
types, quantized file round trips and resource limits, damaged files,
repeated deterministic generation, and failed checkpoint replacement.

## Linux x86-64 results

The measurements used GCC 15.3.1, Release `-O3`, an Intel Core i3-3110M
and the Alaitake-0 checkpoint. The checkpoint SHA-256 was
`69667cbb2c1a222589158e7a1a883043953651f51e1f2e29a07ac6a581067a72`
and the tokenizer SHA-256 was
`e95a35e331daf7779a0965f951f4e86a3bf8041f1a17ebee556ffd8b0a925b49`.
The baseline was built from the preceding commit with the same compiler.
Each round generated 16 tokens for 200 requests using the prompt
`The old bridge was built beside the river and the traveler carried a map. The morning sun`.

| Round | Baseline mean ms | Stage 11 mean ms |
|---|---:|---:|
| 1 | 6.894 | 5.938 |
| 2 | 8.238 | 5.825 |
| 3 | 8.005 | 5.336 |

The baseline was warmed with a separate three-request run. Stage 11 used
three in-process warmup requests. Timings vary with host load. Peak RSS
was approximately 6.2–6.4 MiB for both builds.

The Alaitake-0 compact file was 99,304 bytes versus 1,016,511 bytes for the
training checkpoint, which also contains optimizer state. Floating parameter
storage after loading remained 338,176 bytes. A 500-request compact-file
run generated 16,000 tokens without errors and reported 5.492 MiB peak RSS.

Five greedy prompts matched the floating model's generated tokens in the
Alaitake-0 quantization study. On the larger Stage 10 tuned model, four of
five exported-file responses matched the original text at 16 tokens. The
remaining response differed at its final character. These small samples
do not establish general language quality.

The training profile used batch size 4 and sequence length 32. Three
forward/backward/optimizer steps achieved approximately 2,403 targets/s.
Native and differentiable logits differed by at most 9.54e-7 in that probe.

All six Debug and Release CTest suites passed. A warnings-as-errors Release
build encountered GCC's existing `maybe-uninitialized` warning in the API
JSON implementation. The normal Release build passed.

## ARM64 validation

No native ARM64 or Android device was available for this investigation.
The ARM64 benchmark remains outstanding. Run the commands above on the target
device and record its results separately before closing Stage 11.
