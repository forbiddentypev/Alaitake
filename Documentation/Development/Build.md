# Building and Developing Alaitake

## Requirements

- CMake 3.20 or newer.
- A C++20 compiler (GCC 10+, Clang 11+, or a compatible compiler).
- `make` or `ninja` as the build tool.
- No Python interpreter, Python package, or scripting runtime is required.

## Configuring and Building

From the repository root:

```bash
cmake -S . -B build
cmake --build build -j
```

The default build type is `Release` when no build type is specified.

For a development build with assertions enabled:

```bash
cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build-debug -j
```

## Build Options

| Option | Default | Purpose |
|---|---|---|
| `ALAITAKE_BUILD_TESTS` | `ON` | Build automated tests and register them with CTest. |
| `ALAITAKE_WARNINGS_AS_ERRORS` | `OFF` | Treat project compiler warnings as errors. |

Example strict build:

```bash
cmake -S . -B build -DALAITAKE_WARNINGS_AS_ERRORS=ON
cmake --build build -j
```

## Outputs

- Executables: `build/bin/`
- Libraries: `build/lib/`

The Sandbox executable is produced at `build/bin/Sandbox`. Native development
tools are produced in the same directory: `TokenizerTool`, `DatasetTool`,
`PretrainingTool`, and `RuntimeTool`. The `AlaitakeRuntime` static library is
produced in `build/lib/`.

## Running Sandbox

```bash
./build/bin/Sandbox
```

## Running Tests

```bash
ctest --test-dir build --output-on-failure
```

Tests can also be run directly, for example `./build/bin/AlaitakeCoreTests`,
`./build/bin/AlaitakeTrainingTests`,
`./build/bin/AlaitakeTokenizationTests`,
`./build/bin/AlaitakeModelTests`, or
`./build/bin/AlaitakeRuntimeTests`.

## Platform Support

The build is designed for Linux x86-64, Linux ARM64, and Android ARM64 through Termux.

- CPU-only execution is the baseline; no GPU is required.
- Platform detection is isolated in `Core/Platform.cpp` and uses standard compiler
  predefined macros (for example `__linux__`, `__ANDROID__`, `__x86_64__`,
  `__aarch64__`).
- On Termux, install a C++ toolchain and CMake through the Termux package manager,
  then use the same CMake configure, build, and test commands.
- Linux x86-64 is the current development and verification environment. ARM64 and
  Android ARM64 builds have not yet been verified in this repository.

## Numerical Execution

The current numerical foundation is implemented in `Core/Numerical/` as portable
CPU reference implementations:

- Contiguous row-major tensors with explicit data types, shapes, strides, and
  indexing validation.
- `Float32`/`Float64` CPU reference operations: elementwise arithmetic, scaling,
  matrix multiplication, dot product, `LogSumExp`, and softmax.
- Allocation failures and overflow conditions are returned as explicit `Status`
  errors.

No GPU or third-party numerical library is required. Optional hardware acceleration
is evaluated in `Documentation/Decisions/0001-Numerical-Computing-Foundation.md` and
must remain non-mandatory.

## Automatic Differentiation and Optimization

The current training foundation is implemented in `Training/` as portable CPU
component libraries:

- `Training/Gradients/` provides the eager reverse-mode computational graph,
  central finite-difference gradient validation, and global-norm gradient
  clipping.
- `Training/Optimization/` provides AdamW with decoupled weight decay and a
  linear-warmup/cosine-decay learning-rate scheduler.

These components use the Core floating-point tensor operations and add no
third-party dependencies. Design details are recorded in
`Documentation/Decisions/0002-Automatic-Differentiation-and-Optimization.md`.

## Training Pipeline

The Stage 06 training pipeline is implemented in `Training/` and links against
`AlaitakeModel` so training updates the actual model-owned parameters:

- `Training/DataPipeline/` provides `TextDataset` preprocessing, provenance and
  quality validation, file loading, tokenizer integration, deterministic
  train/validation splits, sequence windows, and reproducible epoch shuffling
  and batching.
- `Training/Pretraining/` provides the model-bound `DifferentiableModel`,
  next-token `CrossEntropyLoss`, and `Trainer` orchestration, including bounded
  incremental stepping through `Trainer::TrainSteps`.
- `Training/Validation/` records and formats training metrics and evaluates
  inference next-token prediction loss and top-1 accuracy.
- `Training/Checkpoints/` provides versioned, checksummed, atomic checkpoints
  containing model configuration, parameters, AdamW state, and global step, plus
  `Checkpoint::RestoreModel` for loading an inference `AlaitakeModel`.

Raw corpora and checkpoint artifacts are intentionally not stored in Git.
Stage 07 adds the deterministic native `DatasetTool` and `PretrainingTool`
utilities:

```bash
./build/bin/DatasetTool generate --output /tmp/opencode/alaitake-stage07/alaitake-0/corpus.txt --seed 20261223
./build/bin/DatasetTool inspect /tmp/opencode/alaitake-stage07/alaitake-0/corpus.txt
./build/bin/PretrainingTool --help
```

The recorded Alaitake-0 dataset, model configuration, training run, evaluation,
and limitations are documented in `Documentation/Training/Alaitake-0.md` and
`Experiments/Reports/Alaitake-0.md`. Design details are recorded in
`Documentation/Decisions/0005-Training-Pipeline.md` and
`Documentation/Decisions/0006-First-Trained-Model.md`.

## Tokenization and Vocabulary

The byte-level BPE tokenization foundation is implemented in
`Model/Tokenization/` as part of `AlaitakeModel`, using only the C++ standard
library and Core status/result types. It provides vocabulary mappings, special
tokens (`<pad>`, `<bos>`, `<eos>`, `<unk>`), deterministic tokenizer training,
encoding/decoding, and versioned save/load for vocabularies and tokenizers.

The native `TokenizerTool` executable is built at `build/bin/TokenizerTool`:

```bash
./build/bin/TokenizerTool train --input corpus.txt --output tokenizer.ala \
  --vocabulary-size 512 --minimum-frequency 2
./build/bin/TokenizerTool inspect tokenizer.ala
./build/bin/TokenizerTool encode tokenizer.ala "Hello, 世界!"
./build/bin/TokenizerTool decode tokenizer.ala "72,101"
```

Design details are recorded in
`Documentation/Decisions/0003-Tokenization-and-Vocabulary.md`.

## Model Architecture

The initial decoder-only Transformer is implemented in `Model/` as part of
`AlaitakeModel`, using only the C++ standard library and Core. It provides:

- `ModelConfig` for centralized dimensions, floating type, positional encoding,
  activation, normalization epsilon, and initialization scale.
- `ModelFactory::Create(config, seed)` for deterministic validation and
  construction of the complete model from an explicit seed.
- Deterministic parameter initialization and owned parameter access through
  `Weight`, `Bias`, and each component's `ParameterTensors()` /
  `MutableParameterTensors()` collection.
- Token and learned absolute positional embeddings, layer normalization, causal
  multi-head self-attention, ReLU/GELU feed-forward networks, residual
  pre-normalization Transformer blocks and stack, a final layer normalization, and
  an untied output projection.
- `AlaitakeModel::Forward(tokenIds)` returning `Logits` of shape
  `{batch, sequence, vocabularySize}` for Int32 or Int64 token IDs of shape
  `{batch, sequence}`. Softmax probabilities are computed only on request through
  `Logits::Probabilities()` or `ComputeSoftmaxProbabilities`.

The model forward pass is CPU-only and uses `Float32` or `Float64` tensors.
Design details are recorded in
`Documentation/Decisions/0004-Model-Architecture.md`.

## Inference Runtime

The Stage 08 `AlaitakeRuntime` static library loads checkpoints and tokenizers
independently of `AlaitakeTraining`, executes cached autoregressive generation
with greedy/temperature/top-k/top-p decoding and stop/context policies, and
enforces memory and checkpoint limits. `RuntimeTool` is the native validation
and measurement utility:

```bash
./build/bin/RuntimeTool --help
./build/bin/RuntimeTool inspect --checkpoint model.ckpt --tokenizer tokenizer.ala
./build/bin/RuntimeTool generate --checkpoint model.ckpt --tokenizer tokenizer.ala \
  --prompt "Alaitake is " --max-new-tokens 24 --temperature 0
./build/bin/RuntimeTool benchmark --checkpoint model.ckpt --tokenizer tokenizer.ala \
  --prompt "One morning, " --max-new-tokens 32 --runs 5
./build/bin/RuntimeTool quantize-study --checkpoint model.ckpt \
  --tokenizer tokenizer.ala --prompt "One morning, " --max-new-tokens 32
```

See `Documentation/Runtime/InferenceRuntime.md` for loading, generation,
memory/performance, quantization investigation, and validation details.

## Dependency Policy

The project uses native C++ and the C++ standard library. Prohibited implementation
languages (Python, C#, JavaScript, TypeScript, and shell scripts as substitutes for
application functionality) must not be introduced directly or through dependencies.

Third-party dependencies are kept in `External/` only when justified. Before adding
one, document:

1. The problem it solves.
2. Platform compatibility (including Linux x86-64, Linux ARM64, and Android ARM64).
3. License and licensing compatibility.
4. Maintenance and integration requirements.
5. Why the dependency is preferable to a small native implementation.

No third-party dependency is currently vendored or required.
