# Alaitake — System Architecture

## 1. Project Overview

Alaitake is an independently developed, general-purpose foundation language model implemented entirely in C++.

Its architecture is divided into independent but interconnected subsystems.

The primary objective is to maintain a strict separation between:

- Model architecture.
- Model training.
- Model inference.
- Model API.
- The external application boundary.
- Supporting infrastructure.

The model must be usable independently of its applications.

The Runtime must expose stable public interfaces so that external applications can interact with the model without depending on its internal implementation.

An external Agent owns the user experience and consumes Alaitake through its
Native API, HTTP API, or C++ SDK. User-facing interfaces can evolve independently
of the fundamental model architecture.

All project implementation must use C++.

---

# 2. Architectural Principles

### 2.1 Modularity

Every subsystem must have a clearly defined responsibility.

Subsystems must expose appropriate interfaces and avoid unnecessary dependencies on internal implementations elsewhere.

### 2.2 Model Independence

The model must not depend on user interfaces, the HTTP server, or any particular application.

### 2.3 Runtime Independence

The Runtime must be capable of loading and executing a model independently of the user-facing applications.

### 2.4 API-First Integration

The model's capabilities must be exposed through a stable native C++ API and an HTTP API.

### 2.5 Training and Inference Separation

Training and inference share the model definition and parameter representation, but their execution responsibilities must remain separate.

### 2.6 Cross-Platform Design

The project must accommodate Linux x86-64 and ARM64 environments, including Android ARM64 through Termux.

### 2.7 Resource Awareness

Memory consumption, CPU performance, optional GPU acceleration, and model quantization must be considered throughout development.

---

# 3. Complete Project Structure

```text
Alaitake/
│
├── AGENTS.md
├── CMakeLists.txt
├── README.md
│
├── Documentation/
│   ├── Architecture.md
│   ├── Research/
│   ├── API/
│   ├── Model/
│   ├── Training/
│   ├── Runtime/
│   ├── Development/
│   └── Decisions/
│
├── Core/
│   ├── CMakeLists.txt
│   ├── Assert.h
│   ├── Assert.cpp
│   ├── Log.h
│   ├── Log.cpp
│   ├── Platform.h
│   ├── Platform.cpp
│   ├── Result.h
│   ├── Status.h
│   ├── Status.cpp
│   └── Numerical/
│       ├── DataType.h
│       ├── DataType.cpp
│       ├── NumericalStability.h
│       ├── NumericalStability.cpp
│       ├── Operations.h
│       ├── Operations.cpp
│       ├── Tensor.h
│       ├── Tensor.cpp
│       ├── TensorShape.h
│       └── TensorShape.cpp
│
├── External/
│   └── README.md
│
├── Model/
│   ├── CMakeLists.txt
│   │
│   ├── Tokenization/
│   │   ├── Tokenizer.h
│   │   ├── Tokenizer.cpp
│   │   ├── Vocabulary.h
│   │   ├── Vocabulary.cpp
│   │   ├── Encoding.h
│   │   ├── Encoding.cpp
│   │   ├── Decoding.h
│   │   └── Decoding.cpp
│   │
│   ├── Embeddings/
│   │   ├── TokenEmbeddings.h
│   │   ├── TokenEmbeddings.cpp
│   │   ├── PositionalEmbeddings.h
│   │   └── PositionalEmbeddings.cpp
│   │
│   ├── Transformer/
│   │   ├── Attention/
│   │   │   ├── SelfAttention.h
│   │   │   ├── SelfAttention.cpp
│   │   │   ├── MultiHeadAttention.h
│   │   │   └── MultiHeadAttention.cpp
│   │   │
│   │   ├── FeedForward/
│   │   │   ├── FeedForward.h
│   │   │   └── FeedForward.cpp
│   │   │
│   │   ├── Normalization/
│   │   │   ├── LayerNormalization.h
│   │   │   └── LayerNormalization.cpp
│   │   │
│   │   ├── Residual/
│   │   │   ├── ResidualConnection.h
│   │   │   └── ResidualConnection.cpp
│   │   │
│   │   ├── TransformerBlock/
│   │   │   ├── TransformerBlock.h
│   │   │   └── TransformerBlock.cpp
│   │   │
│   │   └── TransformerStack/
│   │       ├── TransformerStack.h
│   │       └── TransformerStack.cpp
│   │
│   ├── Inference/
│   │   ├── KeyValueCache.h
│   │   └── KeyValueCache.cpp
│   │
│   ├── Parameters/
│   │   ├── Initialization/
│   │   │   ├── ParameterInitializer.h
│   │   │   └── ParameterInitializer.cpp
│   │   │
│   │   ├── Weights/
│   │   │   ├── Weight.h
│   │   │   └── Weight.cpp
│   │   │
│   │   ├── Biases/
│   │   │   ├── Bias.h
│   │   │   └── Bias.cpp
│   │   │
│   │   ├── ParameterLayout.h
│   │   └── ParameterLayout.cpp
│   │
│   ├── Output/
│   │   ├── OutputProjection.h
│   │   ├── OutputProjection.cpp
│   │   ├── Logits.h
│   │   ├── Logits.cpp
│   │   ├── Probability.h
│   │   └── Probability.cpp
│   │
│   ├── ModelConfig.h
│   ├── ModelConfig.cpp
│   ├── ModelFactory.h
│   ├── ModelFactory.cpp
│   ├── AlaitakeModel.h
│   └── AlaitakeModel.cpp
│
├── Training/
│   ├── CMakeLists.txt
│   ├── DataPipeline/
│   ├── Pretraining/
│   ├── Optimization/
│   │   ├── AdamW.h
│   │   ├── AdamW.cpp
│   │   ├── LearningRateScheduler.h
│   │   └── LearningRateScheduler.cpp
│   ├── Gradients/
│   │   ├── ComputationalGraph.h
│   │   ├── ComputationalGraph.cpp
│   │   ├── GradientCheck.h
│   │   ├── GradientCheck.cpp
│   │   ├── GradientClipping.h
│   │   └── GradientClipping.cpp
│   ├── Distributed/
│   ├── Validation/
│   └── Checkpoints/
│
├── Runtime/
│   ├── CMakeLists.txt
│   ├── Core/
│   │   ├── RuntimeTypes.h
│   │   └── RuntimeTypes.cpp
│   ├── ModelLoader/
│   │   ├── RuntimeModelLoader.h
│   │   └── RuntimeModelLoader.cpp
│   ├── Inference/
│   │   ├── InferenceEngine.h
│   │   └── InferenceEngine.cpp
│   ├── Generation/
│   │   ├── TextGenerator.h
│   │   ├── TextGenerator.cpp
│   │   ├── TokenSampler.h
│   │   └── TokenSampler.cpp
│   ├── Quantization/
│   │   ├── Int8WeightQuantization.h
│   │   ├── Int8WeightQuantization.cpp
│   │   ├── QuantizedModelFile.h
│   │   └── QuantizedModelFile.cpp
│   ├── Memory/
│   │   ├── RuntimeMemory.h
│   │   ├── RuntimeMemory.cpp
│   │   ├── ProcessMemory.h
│   │   └── ProcessMemory.cpp
│   └── Serving/ (reserved for future Runtime service integration)
│
├── API/
│   ├── CMakeLists.txt
│   ├── Native/
│   ├── HTTP/
│   ├── Serialization/
│   └── Include/
│
├── Applications/ (existing CMake reservations only)
│
├── Audio/
│   ├── CMakeLists.txt
│   ├── STT/
│   ├── TTS/
│   └── Processing/
│
├── Evaluation/
│   ├── CMakeLists.txt
│   ├── Benchmarks/
│   ├── Language/
│   ├── Reasoning/
│   ├── Coding/
│   └── Safety/
│
├── Sandbox/
│   ├── CMakeLists.txt
│   ├── SandboxApplication.h
│   ├── SandboxApplication.cpp
│   └── Main.cpp
│
├── SDK/
│   ├── CMakeLists.txt
│   ├── Cpp/
│   ├── Include/
│   └── Examples/
│
├── Tools/
│   ├── CMakeLists.txt
│   ├── TokenizerTool.cpp
│   ├── DatasetTool.cpp
│   ├── PretrainingTool.cpp
│   └── RuntimeTool.cpp
│
├── Tests/
│   ├── Model/
│   ├── Training/
│   ├── Runtime/
│   ├── API/
│   ├── Tokenization/
│   └── Integration/
│
├── Experiments/
│   ├── Configurations/
│   ├── Results/
│   └── Reports/
│
└── build/
```

The structure describes the intended architecture. Future subsystems must be introduced progressively rather than populated with empty placeholder implementations.

## 3.1 Core Subsystem

Location: `Core/`

Provides the foundational facilities shared by all other subsystems.

Responsibilities:

- Platform, compiler, architecture, and build-mode detection.
- Logging with configurable severity levels and output streams.
- Explicit status, error, and result representation.
- Debug assertions.
- Numerical computing foundation:
  - Tensor data types and contiguous row-major tensor representation.
  - Shape and stride validation, indexing, and overflow detection.
  - RAII storage ownership with copy, move, and explicit allocation failure reporting.
  - CPU reference operations: elementwise arithmetic, scaling, matrix multiplication, and dot products.
  - Numerically stable `LogSumExp` and softmax utilities.

Core depends only on the C++ standard library and must not depend on any other Alaitake subsystem. Every other subsystem may depend on Core.

The numerical foundation preserves CPU-only execution as the baseline. Optional hardware acceleration remains non-mandatory and is governed by `Documentation/Decisions/0001-Numerical-Computing-Foundation.md`.

Third-party dependencies are placed in `External/` only when justified and documented according to `Documentation/Development/Build.md`. No third-party dependency is currently required.

---

# 4. Model Subsystem

Location: `Model/`

## Purpose

Contains the complete neural-network definition of Alaitake.

This subsystem defines how text is represented, how information flows through the Transformer, how parameters are organized, and how the model produces output logits.

It must not contain application-specific functionality, HTTP handling, terminal rendering, or training orchestration.

The Stage 05 implementation completes the forward model architecture inside the
`AlaitakeModel` static library. Positional embeddings remain a separate
component so future positional strategies can replace learned absolute
embeddings without rewriting the Transformer. The initial architecture is a
decoder-only, pre-normalization Transformer with causal multi-head
self-attention and untied output projection weights. Design details are recorded
in `Documentation/Decisions/0004-Model-Architecture.md`.

## 4.1 Tokenization

Location: `Model/Tokenization/`

Responsible for converting text into numerical token IDs and reconstructing text from generated token IDs.

The Stage 04 implementation provides a byte-level BPE tokenization foundation:

- `Vocabulary` stores contiguous token IDs, stable special tokens (`pad`, `bos`,
  `eos`, `unk`), unique token byte strings, and versioned serialization/loading.
  It remains independent of the tokenization algorithm.
- `Encoding` implements deterministic byte-level BPE encoding with ordered merge
  rules, optional special-token parsing, BOS/EOS insertion, and `<unk>` fallback
  for bytes missing from a vocabulary.
- `Decoding` reconstructs token bytes, skips special tokens by default with an
  option to include their literal text, and rejects unknown IDs explicitly.
- `Tokenizer` coordinates encoding/decoding, deterministic BPE training from a
  corpus, and versioned tokenizer artifact save/load.
- `Tools/TokenizerTool.cpp` provides native training, inspection, encode, and
  decode commands.

Design details are recorded in
`Documentation/Decisions/0003-Tokenization-and-Vocabulary.md`.

### Tokenizer

Files:
- `Tokenizer.h`
- `Tokenizer.cpp`

Responsibilities:

- Provide the main tokenization interface.
- Coordinate encoding and decoding.
- Manage vocabulary access.
- Expose tokenization configuration.

### Vocabulary

Files:
- `Vocabulary.h`
- `Vocabulary.cpp`

Responsibilities:

- Store token entries.
- Maintain token-to-ID mappings.
- Maintain ID-to-token mappings.
- Support vocabulary serialization and loading.
- Handle special tokens.

Vocabulary must remain independent of the encoding algorithm.

### Encoding

Files:
- `Encoding.h`
- `Encoding.cpp`

Responsibilities:

- Convert input text into tokens.
- Convert tokens into numerical IDs.
- Handle the selected tokenization algorithm.
- Apply appropriate normalization and special-token rules.

### Decoding

Files:
- `Decoding.h`
- `Decoding.cpp`

Responsibilities:

- Convert token IDs into their corresponding tokens.
- Reconstruct readable text.
- Handle special tokens and decoding rules.

## 4.2 Embeddings

Location: `Model/Embeddings/`

Responsible for transforming token IDs into numerical vector representations.

### TokenEmbeddings

Files:
- `TokenEmbeddings.h`
- `TokenEmbeddings.cpp`

Responsibilities:

- Maintain the token embedding parameters.
- Map token IDs into embedding vectors.
- Provide embedding lookup functionality.

`TokenEmbeddings` owns a `{vocabularySize, embeddingDimension}` weight table
and maps Int32 or Int64 token IDs of shape `{batch, sequence}` to embeddings of
shape `{batch, sequence, embeddingDimension}`. Token IDs outside the
vocabulary range return an explicit error.

### PositionalEmbeddings

Files:
- `PositionalEmbeddings.h`
- `PositionalEmbeddings.cpp`

Responsibilities:

- Provide positional information.
- Represent token positions within sequences.
- Support the selected positional encoding strategy.

The architecture must allow the positional representation strategy to evolve without rewriting the entire Transformer.

`PositionalEmbeddings` owns a learned absolute positional table of shape
`{contextLength, embeddingDimension}` and adds the entries for positions
`0..sequenceLength-1` to token embeddings. Sequences longer than the configured
context length and mismatched types or dimensions are rejected.
`PositionalEncodingType` currently supports `LearnedAbsolute`.

## 4.3 Transformer

Location: `Model/Transformer/`

Contains the primary neural-network computation.

### Attention

Files:
- `SelfAttention.h/.cpp`
- `MultiHeadAttention.h/.cpp`

Responsibilities:

- Calculate attention relationships.
- Implement causal attention masking.
- Calculate attention scores.
- Produce contextualized representations.
- Support configurable attention dimensions and heads.

`SelfAttention` computes scaled dot-product attention with causal masking: a query
at position `i` attends only to key and value positions `0..i`. Attention weights
use a max-subtracted exponential softmax for numerical stability.
`MultiHeadAttention` owns query, key, value, and output projection weights and
biases, splits the embedding dimension across heads, invokes `SelfAttention`, and
merges the head outputs.

### FeedForward

Files:
- `FeedForward.h`
- `FeedForward.cpp`

Responsibilities:

- Implement the feed-forward network.
- Transform contextualized representations.
- Support configurable hidden dimensions and activation functions.

`FeedForward` owns up-projection and down-projection weights and biases with
shapes `{embeddingDimension, feedForwardDimension}` and
`{feedForwardDimension, embeddingDimension}`. The selected activation is applied
between the projections; `Relu` and exact `Gelu` are supported.

### Normalization

Files:
- `LayerNormalization.h`
- `LayerNormalization.cpp`

Responsibilities:

- Implement the selected normalization operation.
- Maintain any required learnable parameters.
- Support the normalization configuration of the model.

`LayerNormalization` normalizes over the final dimension using population
variance and the configured epsilon. It owns a learnable scale initialized to
ones and a learnable offset initialized to zeros.

### Residual

Files:
- `ResidualConnection.h`
- `ResidualConnection.cpp`

Responsibilities:

- Implement residual connections.
- Preserve information between neural-network operations.
- Support the selected Transformer block structure.

`ResidualConnection` adds same-shaped floating tensors through the Core `Add`
operation.

### TransformerBlock

Files:
- `TransformerBlock.h`
- `TransformerBlock.cpp`

Responsibilities:

- Compose attention, feed-forward, normalization, and residual operations.
- Define the computation of one Transformer block.
- Maintain the parameters belonging to its components.

`TransformerBlock` implements a pre-normalization residual computation:
`x = x + MultiHeadAttention(LayerNormalization(x))`, followed by
`x = x + FeedForward(LayerNormalization(x))`. Its parameters are the owned
normalization, attention, feed-forward, and bias tensors.

### TransformerStack

Files:
- `TransformerStack.h`
- `TransformerStack.cpp`

Responsibilities:

- Organize repeated Transformer blocks.
- Execute the blocks in sequence.
- Maintain layer ordering.
- Expose the final hidden representations.

`TransformerStack` constructs `transformerLayers` blocks with the same
configuration and passes hidden states through them in order.

The number and dimensions of blocks must be determined by model configuration.

## 4.4 Parameters

Location: `Model/Parameters/`

Responsible for parameter initialization and representation.

Parameters are not an independent neural-network stage. They are numerical values owned by the components that use them.

### Initialization

Files:
- `ParameterInitializer.h`
- `ParameterInitializer.cpp`

Responsibilities:

- Initialize parameters from random distributions.
- Implement selected initialization strategies.
- Support reproducible initialization using explicit random seeds.

### Weights

Files:
- `Weight.h`
- `Weight.cpp`

Responsibilities:

- Represent weight tensors.
- Provide appropriate parameter access.
- Support serialization and restoration.

### Biases

Files:
- `Bias.h`
- `Bias.cpp`

Responsibilities:

- Represent bias tensors.
- Provide parameter access and serialization.

Training must update the actual parameters owned by model components.

Avoid introducing duplicate parameter storage.

`ParameterInitializer` uses a deterministic 64-bit pseudorandom stream and
Box-Muller normal sampling driven by an explicit seed. Weight matrices use the
configured standard deviation; normalization scales are initialized to ones and
all biases and offsets to zeros. Components expose their
actual owned tensors through const and mutable parameter collections. Checkpoint
serialization and restoration are implemented with the Stage 06 training
pipeline.

## 4.5 Output

Location: `Model/Output/`

Responsible for transforming final hidden representations into next-token predictions.

### OutputProjection

Files:
- `OutputProjection.h`
- `OutputProjection.cpp`

Responsibilities:

- Project final hidden states into vocabulary-sized logits.
- Support the selected output projection configuration.
- Support weight tying if the architecture adopts it.

`OutputProjection` owns an untied `{embeddingDimension, vocabularySize}` weight
and a `{vocabularySize}` bias, mapping hidden states of shape
`{batch, sequence, embeddingDimension}` to logits of shape
`{batch, sequence, vocabularySize}`.

### Logits

Files:
- `Logits.h`
- `Logits.cpp`

Responsibilities:

- Represent vocabulary prediction scores.
- Provide the output of the projection stage.
- Preserve logits for training and generation.

`Logits` owns a validated floating rank-3 tensor of shape
`{batch, sequence, vocabularySize}`. `AlaitakeModel::Forward` returns logits and
does not calculate probabilities.

### Probability

Files:
- `Probability.h`
- `Probability.cpp`

Responsibilities:

- Convert logits into probability distributions when required.
- Implement numerically stable softmax.
- Support probability-related processing.

`ComputeSoftmaxProbabilities` validates logits and applies the Core numerically
stable softmax along the vocabulary dimension. Callers request probabilities
explicitly, for example through `Logits::Probabilities()`.

Do not calculate probabilities unnecessarily during training when the selected loss function can operate directly on logits.

## 4.6 ModelConfig

Files:
- `ModelConfig.h`
- `ModelConfig.cpp`

Responsibilities:

- Define vocabulary size.
- Define embedding dimensions.
- Define Transformer depth.
- Define attention head count.
- Define feed-forward dimensions.
- Define context length.
- Define positional encoding configuration.
- Define relevant numerical and architectural settings.

All configurable architecture dimensions must be centralized.

The current configuration supports `Float32` and `Float64`, learned absolute
positional embeddings, and `Relu` or `Gelu` feed-forward activation. Validation
rejects zero dimensions, head counts that do not divide the embedding dimension,
non-positive or non-finite epsilon, invalid initialization standard deviation,
and unsupported data types or enumerations.

## 4.7 ModelFactory

Files:
- `ModelFactory.h`
- `ModelFactory.cpp`

Responsibilities:

- Construct model instances from configurations.
- Coordinate component initialization.
- Validate model configurations.
- Support different model configurations and variants.

`ModelFactory::Create(config, seed)` validates the configuration and constructs
all components in deterministic order using `ParameterInitializer(seed)`. The
same configuration and seed produce identical parameters; different
configurations produce independently sized models.

## 4.8 AlaitakeModel

Files:
- `AlaitakeModel.h`
- `AlaitakeModel.cpp`

Responsibilities:

- Represent the complete neural model.
- Compose embeddings, Transformer stack, and output projection.
- Define the complete forward pass.
- Expose the model's parameter collection to authorized training and serialization systems.

`AlaitakeModel::Forward` accepts Int32 or Int64 token IDs of shape
`{batch, sequence}`, validates non-empty inputs and `sequence <= contextLength`,
and runs token embeddings, learned positional addition, the Transformer stack, a
final layer normalization, and the output projection. It returns `Logits` of
shape `{batch, sequence, vocabularySize}`; invalid token IDs produce explicit
errors. `Configuration()`, `ParameterCount()`, `ParameterTensors()`, and
`MutableParameterTensors()` expose the model configuration and actual owned
parameters.

`Model/Inference/KeyValueCache` and `AlaitakeModel::ForwardWithCache` provide
single-sequence incremental decoding. `PositionalEmbeddings::Apply` accepts a
position offset, and `MultiHeadAttention`, `TransformerBlock`,
`TransformerStack`, and `AlaitakeModel` expose cached forward paths that use the
same Transformer math and parameters as full forward. Cached logits match full
forward on the same prefix. `Model/Parameters/ParameterLayout` exposes the
canonical parameter shapes used by checkpoint validation and runtime memory
planning.

This is the primary model abstraction.

---

# 5. Training Subsystem

Location: `Training/`

## Purpose

Implements the complete training process for independently developing Alaitake.

Training must operate on the actual model parameters and use the same model definition used by inference.

The Stage 06 training pipeline implements the `DataPipeline/`, `Pretraining/`,
`Validation/`, `Checkpoints/`, `Gradients/`, and `Optimization/` components over
Core numerical tensors and the actual `AlaitakeModel` parameters. Design details
are recorded in
`Documentation/Decisions/0005-Training-Pipeline.md`.

### DataPipeline

Files:
- `DataPipeline.h/.cpp`

Responsibilities:

- Dataset loading and validation through `TextDataset`.
- Text preprocessing: UTF-8 BOM removal, line-ending normalization, and ASCII
  whitespace trimming, each optionally disabled.
- Required provenance metadata (`name`, `source`, `license`, `version`, `notes`)
  with empty or placeholder values rejected, plus quality policy enforcement for
  document count, minimum document/total characters, and duplicate fraction.
- Integration with an existing `Tokenizer` and `EncodeOptions`.
- Deterministic train/validation token-stream partitioning and next-token window
  construction with configurable sequence length, stride, and vocabulary bound.
- Deterministic epoch shuffling and batching from an explicit `shuffleSeed`,
  with optional drop-last behavior and a separate unshuffled validation stream.

`DataPipeline` validates that the encoded token stream is long enough for the
requested windows and split, exposes token/sample/batch counts and the maximum
encoded token ID, and returns explicit errors for invalid indices or
incompatible data. `TextDataset::Load` reads UTF-8 text files and separates
documents by blank lines.

### Pretraining

Files:
- `DifferentiableModel.h/.cpp`
- `CrossEntropyLoss.h/.cpp`
- `Trainer.h/.cpp`

Responsibilities:

- Bind the actual owned `AlaitakeModel` parameter tensors to differentiable
  graph leaves without duplicating parameter storage.
- Mirror the model forward pass in the autograd graph and compute mean next-token
  cross-entropy loss directly on logits.
- Orchestrate optimization steps: forward, loss, backward, global-norm gradient
  clipping, AdamW update, learning-rate scheduling, metrics logging, validation
  evaluation, and checkpoint saving.

`DifferentiableModel::Forward` produces logits matching
`AlaitakeModel::Forward`. `Trainer::Create` validates model/data compatibility
(sequence length within context length and token IDs within vocabulary),
computes validation loss over all validation batches, and resumes from a
checkpoint through `Trainer::Resume`, restoring model parameters, AdamW state,
and the global step. `Trainer::TrainSteps` runs a bounded number of additional
steps up to `config.totalSteps` so callers can perform periodic validation
without resetting trainer state. Resume uses the caller-supplied schedule and
data pipeline and the checkpoint's optimizer configuration.

The initial objective is autoregressive next-token prediction. Stage 07 trains
Alaitake-0 from random initialization with this pipeline and documents the
measured results in `Documentation/Training/Alaitake-0.md`. Training evaluation
restores an independent `AlaitakeModel` through `Checkpoint::RestoreModel` and
runs `AlaitakeModel::Forward`; Stage 08 adds the independent `AlaitakeRuntime`
library and `RuntimeTool` for checkpoint loading, cached greedy/sampled
generation, context/memory limits, and CPU performance measurement.

### Instruction Tuning

`Training/InstructionTuning/` builds batches from explicit user/assistant
examples with optional prior turns. It masks prompt and right-padding targets
in cross-entropy, including in the backward pass. Assistant tokens and the
end-of-sequence token contribute to the objective. Training starts a new AdamW
optimizer over the supplied Alaitake model parameters. Validation reports
token-weighted loss and accuracy without updating parameters.

`InstructionTool` loads an Alaitake checkpoint and its matching tokenizer,
trains on a separate instruction dataset, saves a checkpoint, and evaluates
generated answers on a held-out dataset through the Native API. `InstructionCorpusTool` expands
original synthetic examples while excluding prompts in the validation and
benchmark files. The Stage 10 experiment and its limitations are documented in
`Documentation/Training/Stage10-Instructions.md`.

### Optimization

Responsible for:

- Optimizer implementations.
- Learning-rate scheduling.
- Optimization configuration.
- Parameter updates.

The current implementation provides AdamW with decoupled weight decay,
per-parameter bias-correction step tracking, and exportable/restorable
`AdamWState`, plus a linear-warmup/cosine-decay learning-rate scheduler.

### Gradients

Responsible for:

- Gradient representation and accumulation.
- Reverse-mode propagation.
- Model-specific forward/backward graph operations.
- Gradient clipping and central finite-difference validation.

The implementation provides an eager reverse-mode computational graph over
floating-point tensors. In addition to Core operations (`Add`, `Subtract`,
`Multiply`, `Scale`, `MatrixMultiply`, `Dot`, `Sum`, `Relu`), Stage 06 adds
model-oriented operations: `EmbeddingLookup`, `AddPositional`, `Linear`,
`LayerNorm`, `Gelu`, and `CausalSelfAttention`. Parameters can bind directly to
external model-owned tensors. The graph supports persistent accumulation and
explicit zeroing, and `CheckGradients` performs central finite-difference
validation.

### Distributed

Responsible for future distributed-training capabilities.

Must not make distributed execution mandatory for local experiments.

### Validation

Files:
- `TrainingMetrics.h/.cpp`

Responsibilities:

- `TrainingStepMetrics` records step, epoch, batch index, learning rate, loss,
  gradient norm, clipping scale, and clipping state.
- `FormatTrainingMetrics` renders stable human-readable log lines.
- Training observers receive metrics after every completed step.
- `Trainer::EvaluateValidationLoss` computes token-weighted mean validation loss
  over all validation batches without modifying parameters.
- `NextTokenEvaluation` computes validation loss and top-1 next-token accuracy
  through `AlaitakeModel::Forward` and the inference logits path, without an
  autograd graph, for evaluation of restored checkpoints.

### Checkpoints

Files:
- `Checkpoint.h/.cpp`

Responsibilities:

- Save model configuration, owned parameter tensors, AdamW configuration and
  moments, per-parameter step counts, and global step.
- Versioned binary format with a magic header, explicit bounds/range checks, and
  an FNV-1a checksum over the payload.
- Validate parameter/optimizer tensor layouts, finiteness, non-negative second
  moments, and step-count consistency on load and save.
- Atomic replacement through a temporary file in the destination directory.
- Support exact resumable training and Float32/Float64 model configurations.
- `RestoreModel` validates a checkpoint and restores its configuration and
  parameter tensors into an independent `AlaitakeModel` for inference.

---

# 6. Runtime Subsystem

Location: `Runtime/`

## Purpose

Executes trained Alaitake models independently of training and applications.

The Runtime is the primary execution environment for model inference. The Stage
08 implementation is the static library `AlaitakeRuntime`, which links against
`AlaitakeModel` and `AlaitakeCore` and does not depend on `AlaitakeTraining`.
Design, usage, validation, and measurements are recorded in
`Documentation/Runtime/InferenceRuntime.md` and
`Documentation/Decisions/0007-Inference-Runtime.md`.

### Core

`Runtime/Core/RuntimeTypes.{h,cpp}` defines runtime limits (checkpoint bytes,
planned inference bytes, maximum new tokens), loaded model metadata,
generation options, stop reasons, generation results, streaming callback, and
option/limit validation.

### ModelLoader

`Runtime/ModelLoader/RuntimeModelLoader.{h,cpp}` independently parses and
validates versioned checkpoints: checksum, header/configuration, canonical
parameter layouts, finite values, structural AdamW state, and trailing bytes.
It rejects malformed files and enforces configured limits before constructing
an independent `AlaitakeModel` and moving restored parameter tensors into it.
It also loads tokenizer artifacts and validates vocabulary size against the
model configuration.

### Inference

`Runtime/Inference/InferenceEngine.{h,cpp}` owns a loaded model, tokenizer,
limits, and memory plan. It exposes encode/decode, validated full-sequence
forward, and prompt/token generation. Cached decoding uses
`Model/Inference/KeyValueCache` and `AlaitakeModel::ForwardWithCache`; the
Runtime does not duplicate Transformer math.

### Generation

`Runtime/Generation/TokenSampler.{h,cpp}` and `TextGenerator.{h,cpp}` implement
deterministic greedy decoding (`temperature = 0`) and SplitMix64-sampled
decoding with temperature, top-k, and top-p filtering. Generation validates
inputs/options, supports EOS and custom stop token IDs, maximum new tokens,
context overflow reject/trailing-truncation policies, stop reason reporting, and
streaming token callbacks. Generation logic remains separate from the
Transformer implementation.

### Quantization

`Runtime/Quantization/Int8WeightQuantization.{h,cpp}` provides offline
symmetric per-row signed-int8 quantization, dequantization, and reconstruction
error metrics for rank-2 parameter matrices. `QuantizedModelFile` stores
rank-2 matrices as int8 values with per-row scales in a versioned inference
file. The Runtime reconstructs floating tensors on load and executes the
existing floating kernels. Compact storage does not reduce resident model
parameter memory or provide int8 compute acceleration.

### Memory

`Runtime/Memory/RuntimeMemory.{h,cpp}` computes exact parameter and key-value
cache bytes plus a conservative workspace estimate and enforces memory limits.
`ProcessMemory.{h,cpp}` reports process resident/peak memory where `/proc` is
available. Cached inference reuses the key-value cache across decoding steps.

### Serving

The Runtime remains independent of network serving. Stage 09 implements
HTTP serving in `API/HTTP/` over the public native API.

---

# 7. API Subsystem

Location: `API/`

## Purpose

Provides the official external interface for interacting with Alaitake.

This subsystem is a fundamental architectural component, not an optional application feature.

External applications must never need to include internal Transformer implementation headers to use Alaitake.

The API must communicate with the Runtime through defined interfaces.

## 7.1 Native API

Location: `API/Native/`

Provides the native C++ interface.

Expected public interface:

- Model loading.
- Model unloading.
- Text generation.
- Conversational generation.
- Streaming generation.
- Tokenization.
- Detokenization.
- Model information.
- Capability discovery.
- Runtime status.

The interface must be suitable for use by independently developed C++ applications.

## 7.2 HTTP API

Location: `API/HTTP/`

Provides network-based access to Alaitake.

Initial endpoint contract:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/v1/health` | Runtime health |
| GET | `/v1/models` | Available models |
| GET | `/v1/models/{model_id}` | Model information |
| GET | `/v1/capabilities` | Supported capabilities |
| POST | `/v1/tokenize` | Tokenization |
| POST | `/v1/detokenize` | Detokenization |
| POST | `/v1/generate` | Text generation |
| POST | `/v1/chat/completions` | Conversational generation |

Streaming generation should support Server-Sent Events (SSE).

The HTTP API must be versioned and documented.

## 7.3 Streaming

Location: `API/Include/Alaitake/API/Streaming.h` and `API/HTTP/`

Responsible for:

- Streaming generated tokens.
- Event formatting.
- Stream termination.
- Error propagation.
- Cancellation where supported.

## 7.4 Serialization

Location: `API/Serialization/`

Responsible for:

- Request serialization.
- Response serialization.
- Model and capability information serialization.
- Consistent error representation.

JSON is the initial HTTP API serialization format.

## 7.5 Compatibility

Location: `API/Compatibility/`

Reserved for optional compatibility adapters for established API conventions.

An OpenAI-compatible HTTP interface may be implemented here without replacing the native API.

## 7.6 Public Include

Location: `API/Include/`

Contains stable public headers intended for external consumers.

Public headers must not expose unnecessary internal implementation details.

## API Design Requirements

The API must:

- Be independent of user-facing terminal and desktop interfaces.
- Be usable without launching Sandbox.
- Support local runtime access.
- Support remote access through HTTP.
- Expose consistent error handling.
- Support streaming where implemented.
- Have clear versioning rules.
- Be documented and tested independently.

The API is the official boundary between Alaitake and external software.

---

# 8. External Agent and Application Boundary

Alaitake is an independent foundation-model platform. A separate Agent owns
terminal and desktop interfaces, conversation management and history, commands,
user configuration, memory and personality, skills and tools, planning,
orchestration, and external integrations.

The Agent and other external applications consume the Native API, HTTP API, or
C++ SDK. Alaitake provides model architecture and training, tokenization,
loading and inference, generation and supported modalities, Runtime management,
and the public interfaces. Applications supply conversation messages and
generation settings through those interfaces as needed.

The existing `Applications/` CMake entries reserve a build location and
currently contain no user-facing implementation. Alaitake does not implement a
user-facing CLI, desktop application, Agent loop, application memory, or tool
orchestration. RuntimeTool, TokenizerTool, DatasetTool, PretrainingTool, and
Sandbox remain development and integration-testing utilities.

---

# 9. Audio Subsystem

Location: `Audio/`

## Purpose

Provides future speech-related capabilities.

Audio processing must remain independent of the original text-model implementation.

### STT

Responsible for future speech-to-text functionality.

Expected capabilities:

- Audio input.
- Audio preprocessing.
- Speech recognition.
- Text transcription.

### TTS

Responsible for future text-to-speech functionality.

Expected capabilities:

- Text input.
- Speech synthesis.
- Audio output.
- Voice configuration.

### Processing

Responsible for common audio infrastructure.

Future audio API operations:

- `POST /v1/audio/transcriptions`
- `POST /v1/audio/speech`

These capabilities must be introduced progressively.

---

# 10. Evaluation Subsystem

Location: `Evaluation/`

## Purpose

Measures actual model performance and reliability.

### Benchmarks

Provides reusable evaluation infrastructure.

### Language

Evaluates language understanding and generation.

### Reasoning

Evaluates mathematical and logical reasoning capabilities.

### Coding

Evaluates programming-related capabilities.

### Safety

Evaluates model behaviour, instruction handling, and safety characteristics.

Evaluation must use documented datasets and reproducible configurations.

Do not report benchmark results that have not actually been measured.

---

# 11. Sandbox Subsystem

Location: `Sandbox/`

## Purpose

Provides a standalone development application for testing the integrated Alaitake system.

The Sandbox is the primary development and manual verification entry point.

It must allow engineers to test the model and its supporting systems without
relying on an external Agent or application.

### SandboxApplication.h

Declares the Sandbox application class.

Responsibilities:

- Define application lifecycle interfaces.
- Define initialization and shutdown.
- Define the execution loop.
- Coordinate Sandbox subsystems.

### SandboxApplication.cpp

Implements the Sandbox application.

Responsibilities:

- Initialize the required systems.
- Load a configured model when available.
- Initialize the Runtime.
- Exercise the Native API.
- Execute development tests.
- Display diagnostic information.
- Handle shutdown and errors.

### Main.cpp

Contains the application's entry point.

Responsibilities:

- Construct the Sandbox application.
- Start application execution.
- Handle top-level failures.
- Return the appropriate process exit code.

### Sandbox Requirements

The Sandbox must support testing:

- Model configuration.
- Tokenizer and vocabulary.
- Token encoding and decoding.
- Parameter initialization.
- Model construction.
- Forward-pass execution.
- Output projection.
- Text generation.
- Model loading.
- Native API operations.
- HTTP API integration where configured.

It must support lightweight tests that do not require a fully trained model.

A model-dependent test must clearly distinguish between a missing model checkpoint and a model execution failure.

The Sandbox must not become a second implementation of the model or Runtime.

---

# 12. SDK Subsystem

Location: `SDK/`

## Purpose

Provides reusable development interfaces and integration examples for external C++ applications.

### Cpp

Contains the supported C++ SDK interface and usage helpers.

### Examples

Contains minimal, working examples demonstrating:

- Connecting to a local Runtime.
- Connecting to a remote HTTP endpoint.
- Loading model information.
- Sending conversational requests.
- Receiving streaming responses.

The SDK must use the official API contract.

---

# 13. Tools Subsystem

Location: `Tools/`

Contains supporting native C++ development utilities.

Current utilities:

- `TokenizerTool` — deterministic BPE tokenizer training, inspection, encode,
  and decode.
- `DatasetTool` — deterministic Alaitake-0 synthetic corpus generation and
  inspection.
- `PretrainingTool` — native training, validation/next-token evaluation, and
  autoregressive text generation using the training pipeline, checkpoint
  restoration, and `AlaitakeModel` forward path.
- `InstructionCorpusTool` and `InstructionTool` — deterministic synthetic
  instruction data expansion, masked instruction tuning, and held-out
  generation evaluation.

Potential future responsibilities include vocabulary inspection, model metadata
inspection, checkpoint inspection, model configuration validation, and benchmark
utilities. Tools must not become a dumping ground for unrelated functionality.

---

# 14. Tests Subsystem

Location: `Tests/`

Contains automated tests for individual subsystems and their integration.

Tests must be organized according to the subsystem they validate.

Required testing areas:

- Model construction.
- Tokenizer correctness.
- Vocabulary integrity.
- Embedding operations.
- Attention calculations.
- Transformer block execution.
- Parameter initialization.
- Forward-pass correctness.
- Gradient calculations.
- Training operations.
- Checkpoint serialization.
- Runtime inference.
- API contracts.
- Generation behaviour.
- Integration between subsystems.

Tests must use small configurations wherever possible.

Full-scale training must never be required to run the ordinary test suite.

Automated tests use the lightweight in-repository harness in `Tests/TestHarness.h` and `Tests/TestHarness.cpp`, are registered with CTest, and must not require Python or an external test framework.

---

# 15. Experiments Subsystem

Location: `Experiments/`

Contains reproducible research experiments.

### Configurations

Stores experiment configurations.

### Results

Stores machine-readable experiment results and measurements.

### Reports

Stores summaries and research findings.

Experiments must identify:

- Model configuration.
- Dataset version.
- Random seed.
- Training configuration.
- Software version.
- Evaluation results.

Experiments must not silently overwrite previous results.

---

# 16. Dependency and Communication Architecture

The intended dependency direction is:

```text
External Agents and applications
          │
          ├────────► SDK ──────┐
          │                    │
          └────────────────────┤
Sandbox ───────────────────────┤
                               ▼
                         Native / HTTP API
                    │
                    ▼
                 Runtime
                    │
                    ▼
                   Model

Training ──────────► Model
    │
    └──────────────► Parameters

Evaluation ────────► Model / Runtime / API

Audio ────────────► API / Runtime
```

The diagram describes logical integration, not permission for arbitrary direct dependencies.

Subsystems must communicate through deliberate public interfaces.

In particular:

- External Agents and applications communicate through the API or SDK.
- API communicates through Runtime.
- Runtime executes Model.
- Training operates on Model and its parameters. Stage 06 differentiates the
  shared model definition directly through parameters owned by
  `AlaitakeModel`; no duplicate parameter storage is introduced.
- Evaluation uses the appropriate public model, runtime, or API interfaces.
- Audio capabilities are exposed through future API extensions.
- Sandbox integrates components for development and testing.

Avoid circular dependencies.

Core is the foundation beneath every subsystem: all subsystems may depend on Core, and Core depends on none of them.

---

# 17. Build System

The root `CMakeLists.txt` is responsible for configuring the project and coordinating its build targets.

The project must be organized into logical CMake targets.

Expected build outputs:

- Core model library.
- Training library.
- Runtime library.
- API library and server executable where applicable.
- Sandbox executable.
- Automated test executables.

The Sandbox executable must be generated at:

```text
build/bin/Sandbox
```

The intended build commands are:

```bash
cmake -S . -B build

cmake --build build -j

./build/bin/Sandbox
```

The build configuration must support Debug and Release configurations.

Platform-specific settings must be isolated appropriately.

Do not make optional future subsystems mandatory build dependencies.

## 17.1 Current Build Configuration

The current build configuration:

- Uses C++20 with compiler extensions disabled.
- Provides the `AlaitakeCore`, `AlaitakeModel`, `AlaitakeTraining`,
  `AlaitakeRuntime`, `AlaitakeAPI`, and `AlaitakeSDK` static libraries and
  enforces project warnings through the
  `AlaitakeBuildOptions` interface target.
- Provides the `Sandbox`, `TokenizerTool`, `DatasetTool`, `PretrainingTool`,
  and `RuntimeTool` executables and automated test executables (`CoreTests`,
  `TrainingTests`, `TokenizationTests`, `ModelTests`, `RuntimeTests`).
- Provides `SdkExample` and `ApiTests` for the native and HTTP API.
  `AlaitakeAudio` and `AlaitakeEvaluation` remain reserved interface targets.
- Documents the public contract and versioning in
  `Documentation/API/PublicAPI.md`. HTTP transport uses POSIX sockets on the
  supported Linux and Android targets.
- Provides `ALAITAKE_BUILD_TESTS` (default `ON`) and
  `ALAITAKE_WARNINGS_AS_ERRORS` (default `OFF`) CMake options.
- Places executables in `build/bin/` and libraries in `build/lib/`.
- Registers automated tests with CTest; run them with:

```bash
ctest --test-dir build --output-on-failure
```

Detailed build and development procedures are documented in `Documentation/Development/Build.md`.

---

# 18. Implementation Order

The project must be developed incrementally.

## Phase 1 — Project Foundation

- Root CMake configuration.
- Directory organization.
- Core shared types.
- Initial model configuration.
- Sandbox application.
- Automated testing foundation.

## Phase 2 — Tokenization

- Vocabulary.
- Tokenizer.
- Encoding.
- Decoding.
- Serialization.
- Tokenization tests.

## Phase 3 — Numerical and Model Foundation

- Tensor and numerical operations.
- Parameter representation.
- Parameter initialization.
- Embeddings.
- Attention.
- Feed-forward networks.
- Normalization.
- Residual connections.
- Transformer blocks.
- Transformer stack.
- Output projection.

## Phase 4 — Complete Model

- AlaitakeModel.
- ModelFactory.
- Forward pass.
- Model validation.
- Integrated model tests.

## Phase 5 — Training

- Data pipeline.
- Gradient computation.
- Loss calculation.
- Optimization.
- Pretraining.
- Checkpointing.
- Validation.

## Phase 6 — Runtime and Generation

- Model loading.
- Inference.
- Autoregressive generation.
- Sampling.
- Quantization groundwork.
- Resource management.

## Phase 7 — API and SDK

- Native API.
- HTTP API.
- Streaming.
- Serialization.
- API documentation.
- API integration tests.
- C++ SDK and integration examples.

## Phase 8 — Evaluation and Expansion

- Benchmarks.
- Performance improvements.
- Cross-platform validation.
- Future modality capabilities and public interface extensions.

This order is a development guide, not permission to implement incomplete future systems prematurely.

---

# 19. Definition of Completion

A subsystem is complete only when:

1. Its responsibilities are implemented.
2. Its public interface is defined.
3. Its dependencies are appropriate.
4. Its implementation compiles.
5. Its relevant tests pass.
6. Its integration works.
7. Its documentation reflects its actual implementation.

The repository must always represent the real state of the project.

Do not create empty folders and claim the architecture is implemented.

Do not expose API endpoints that return fabricated model responses.

Do not claim training functionality exists when only forward inference is implemented.

Do not describe an untrained model as an intelligent general-purpose assistant.

---

# 20. Final Architectural Objective

Alaitake must be developed as a complete, modular, native C++ foundation-model system.

Its Model defines the neural network.

Its Training subsystem develops the learned parameters.

Its Runtime executes the trained model.

Its API exposes the model's capabilities to external software.

External Agents and applications provide the user experience through its public
interfaces.

Its Sandbox provides an integrated development and testing environment.

Every subsystem must have a clear purpose, a defined interface, and a verifiable implementation.

**The objective is not simply to make Alaitake run. The objective is to build Alaitake correctly, from the model architecture to the external API.**
