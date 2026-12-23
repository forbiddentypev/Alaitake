# Alaitake

Alaitake is an independently developed foundation-model platform written in
C++20. Its tokenizer, Transformer, training pipeline, and inference runtime
are built in the project. Models start from random initialization.

## Current status

Alaitake can train and run a small decoder-only language model. Its current
models have limited language ability. The Stage 10 instruction-tuning pilots
did not establish practical general-purpose conversation. Stage 10 remains
open.

Stage 11 adds generation and memory improvements, compact quantized model
files, and checkpoint replacement improvements. Linux x86-64 validation is
recorded. Native ARM64 and Android Termux benchmarking remains outstanding.

## What is included

- **Model** — configurable causal Transformer with token and learned position
  embeddings, multi-head attention, feed-forward layers, normalization,
  residual connections, and an output projection.
- **Tokenization** — independently trained byte-level BPE, vocabulary
  serialization, encoding, and decoding.
- **Training** — dataset preparation, batching, forward and backward
  propagation, cross-entropy, gradient accumulation and clipping, AdamW,
  learning-rate scheduling, validation, and resumable checkpoints.
- **Runtime** — CPU inference with a key-value cache, greedy or sampled
  generation, streaming callbacks, stop controls, and memory limits.
- **Model storage** — versioned training checkpoints and compact int8
  inference files. Compact files reconstruct floating-point weights on load.
  They reduce disk usage, with no current int8 compute acceleration.
- **Interfaces** — Native C++ API, versioned HTTP endpoints with streaming,
  and a C++ SDK for external applications.
- **Development tools** — Sandbox, RuntimeTool, TokenizerTool, DatasetTool,
  PretrainingTool, and evaluation utilities.

A separate Agent can use the Native API, HTTP API, or SDK to provide chat,
history, tools, and other user-facing features. Alaitake does not include a
user-facing chat application.

## Build and test

Requirements are CMake 3.20 or later and a C++20 compiler. CPU execution is
available without a GPU.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/bin/Sandbox
```

For a Debug build, use a separate directory.

```bash
cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build-debug -j2
ctest --test-dir build-debug --output-on-failure
```

The API integration tests use a local HTTP endpoint. See the
[build guide](Documentation/Development/Build.md) for platform notes and
build options.

## Run a model

Use a matching Alaitake checkpoint and tokenizer. Training artifacts are kept
outside Git. The development tool generates a continuation from a prompt.

```bash
./build/bin/RuntimeTool inspect --checkpoint model.ckpt --tokenizer tokenizer.ala
./build/bin/RuntimeTool generate --checkpoint model.ckpt --tokenizer tokenizer.ala \
  --prompt "One morning, " --max-new-tokens 32 --temperature 0
```

To export a compact inference file to a new path

```bash
./build/bin/RuntimeTool quantize-export --checkpoint model.ckpt --output model.q8
./build/bin/RuntimeTool benchmark --checkpoint model.q8 --tokenizer tokenizer.ala \
  --prompt "One morning, " --max-new-tokens 32 --warmup 3 --runs 100
```

Compact files cannot resume training. Keep the original checkpoint and
matching tokenizer.

Linux x86-64 has been tested. Linux ARM64 and Android ARM64 through Termux
are target platforms. Native ARM64 measurements and Termux execution still
need validation.

## Results and limitations

Alaitake-0 has 84,544 parameters and was trained on a small synthetic corpus.
Its validation loss fell from 5.9543 to 1.9301. The Stage 10 pilot and larger
155,776-parameter experiment produced unreliable responses on a small
benchmark. These results do not establish general-purpose language ability.

Stage 11 measurements show faster generation on the tested x86-64 workload.
Quantized output can differ from floating-point output. Evaluate quality on
representative prompts before using a compact model.

## Documentation

- [System architecture](Documentation/Architecture.md)
- [Development roadmap](Documentation/Development/Stages.md)
- [Build guide](Documentation/Development/Build.md)
- [Public API and SDK](Documentation/API/PublicAPI.md)
- [Inference runtime](Documentation/Runtime/InferenceRuntime.md)
- [Performance and reliability results](Documentation/Runtime/PerformanceReliability.md)
- [Alaitake-0 training results](Documentation/Training/Alaitake-0.md)
- [Stage 10 pilot results](Experiments/Results/Stage10-pilot.md)
- [Training investigation](Documentation/Research/TrainingInvestigation.md)
- [Controlled pretraining plan](Documentation/Research/ControlledPretrainingPlan.md)
- [Development instructions](AGENTS.md)

## License

See [LICENSE](LICENSE).
