# 0004 — Core Model Architecture

- Status: Accepted
- Date: 2026-12-23
- Development stage: 05 — Core Model Architecture

## Context

Stage 05 requires the initial Alaitake neural-network architecture implemented in
native C++, built independently from random initialization, and configurable
without scattering architectural dimensions through the codebase. The model
must:

- Define centralized configuration and owned parameter representations.
- Embed token IDs and add positional information.
- Implement normalization, causal self-attention, feed-forward networks, and
  residual connections.
- Compose Transformer blocks and a configurable stack.
- Produce vocabulary logits and optional probability distributions.
- Prevent attention to future tokens.
- Keep module dimensions and parameter counts consistent with configuration.
- Expose the actual owned parameters for future training and serialization.

Training and inference use the same model definition. Stage 05 is forward-only;
the full differentiable training pipeline, loss, and checkpoints belong to
Stage 06.

## Decision

The Stage 05 model implementation lives in `Model/` as part of the
`AlaitakeModel` static library, depending on `AlaitakeCore` and using only the
C++ standard library.

### Model Configuration

`ModelConfig` centralizes:

- `vocabularySize`
- `embeddingDimension`
- `transformerLayers`
- `attentionHeadCount`
- `feedForwardDimension`
- `contextLength`
- `layerNormEpsilon`
- `initializationStandardDeviation`
- `dataType` (`Float32` or `Float64`)
- `positionalEncoding` (`LearnedAbsolute`)
- `feedForwardActivation` (`Relu` or `Gelu`)

Validation rejects zero dimensions, embedding dimensions not divisible by the
attention head count, non-finite/non-positive epsilon, non-finite/negative
initialization standard deviation, non-floating data types, and unsupported
enumerations. Every component derives its dimensions from configuration or
validated explicit arguments.

### Parameters and Initialization

- `Weight` owns a non-empty floating tensor of rank at least one; `Bias` owns a
  non-empty rank-1 floating tensor.
- `ParameterInitializer(seed)` uses a deterministic SplitMix64 stream and
  Box-Muller normal sampling. Normal weights use the configured standard
  deviation; normalization scales are initialized to ones; biases, offsets, and
  normalization offsets are initialized to zeros.
- Components expose their actual owned tensors through
  `ParameterTensors()`/`MutableParameterTensors()`. The model concatenates these
  collections; no duplicate parameter storage is introduced.
- Parameter ordering is stable by construction. The same configuration and seed
  produce identical parameters; parameter serialization/restoration is deferred
  to Stage 06 checkpointing.

### Embeddings and Normalization

- `TokenEmbeddings` owns a `{vocabularySize, embeddingDimension}` table and maps
  Int32 or Int64 token IDs of shape `{batch, sequence}` into
  `{batch, sequence, embeddingDimension}` vectors. Negative or out-of-range IDs
  are rejected.
- `PositionalEmbeddings` owns a learned absolute table of shape
  `{contextLength, embeddingDimension}`, adds position entries
  `0..sequenceLength-1`, rejects sequences beyond the context length, and remains
  a separate component so future positional strategies do not require rewriting
  the Transformer.
- `LayerNormalization` normalizes over the final dimension using population
  variance, the configured epsilon, a learnable scale initialized to ones, and a
  learnable offset initialized to zeros.

### Causal Attention

- `MultiHeadAttention` owns query, key, value, and output projection weights of
  shape `{D, D}` plus `{D}` biases, and splits the embedding dimension into
  `attentionHeadCount` equal heads of dimension `D / attentionHeadCount`.
- `SelfAttention` computes scaled dot-product attention with scale
  `1 / sqrt(headDimension)` and causal masking: query position `i` attends only
  to key/value positions `0..i`.
- Row softmax subtracts the maximum score for numerical stability. Attention
  accumulation uses `double` intermediates and converts results to the model's
  declared floating type.
- All attention heads are merged and projected by the output projection, with
  residual addition outside the attention module.

### Feed-Forward Network and Transformer Composition

- `FeedForward` owns an up projection `{D, FF}` plus `{FF}` bias and a down
  projection `{FF, D}` plus `{D}` bias. It supports ReLU and exact GELU using
  `std::erf`.
- `ResidualConnection` adds same-shaped floating tensors through Core `Add`.
- `TransformerBlock` uses pre-normalization residuals:
  - `x = x + MultiHeadAttention(LayerNormalization(x))`
  - `x = x + FeedForward(LayerNormalization(x))`
- `TransformerStack` builds `transformerLayers` blocks in configuration order
  and executes them sequentially.
- `AlaitakeModel` applies a final `LayerNormalization` after the stack and before
  the output projection.

### Output, Logits, and Probabilities

- `OutputProjection` owns an untied `{embeddingDimension, vocabularySize}`
  weight and `{vocabularySize}` bias and produces logits of shape
  `{batch, sequence, vocabularySize}`.
- `Logits` validates floating rank-3 output tensors and preserves them for future
  training and generation. `AlaitakeModel::Forward` returns logits and does not
  compute probabilities.
- `ComputeSoftmaxProbabilities` validates logits and applies Core's numerically
  stable softmax along the vocabulary dimension when callers explicitly request
  probabilities, for example through `Logits::Probabilities()`.

### Model Factory and Parameter Counts

`ModelFactory::Create(config, seed)` validates configuration and constructs token
embeddings, positional embeddings, the Transformer stack, final normalization,
and output projection in deterministic order from one explicit seed.

Let `D = embeddingDimension`, `FF = feedForwardDimension`, `V = vocabularySize`,
`C = contextLength`, and `L = transformerLayers`. The initial architecture's
parameter count is:

- Per block: `4D^2 + 2D*FF + 9D + FF`
  - two layer normalizations: `4D`
  - attention projections and biases: `4D^2 + 4D`
  - feed-forward projections and biases: `2D*FF + FF + D`
- Whole model: `2VD + CD + L*(4D^2 + 2D*FF + 9D + FF) + 2D + V`

Tests verify these counts and expose parameter collections containing the same
total number of actual tensor elements.

### Validation and Tests

`AlaitakeModel::Forward` accepts Int32 or Int64 token IDs of shape
`{batch, sequence}`, validates non-empty inputs, checks
`sequence <= contextLength`, validates vocabulary ranges, and returns explicit
errors for invalid types, shapes, or values.

`Tests/Model/ModelTests.cpp` covers:

- Configuration validation and invalid settings.
- Deterministic initialization, bias/scale initialization, and error paths.
- Layer normalization and affine parameters.
- Token and positional embedding exact lookup and validation.
- Causal masking and scaled self-attention.
- Multi-head attention, ReLU and GELU feed-forward behavior.
- Residual addition, block composition, stack ordering, and parameter counts.
- Output projection, logits validation, softmax probabilities, and error paths.
- Deterministic model factory construction with Float32 and Float64 configs.
- Full forward passes across multiple sequence lengths, batches, configurations,
  and integer token types.
- Causal invariance to future tokens and prefix consistency.
- Invalid model inputs and range errors.

## Limitations

- The Stage 05 model is forward-only and is not yet connected to the
  differentiable computational graph; Stage 06 adds training integration, loss
  computation, optimization over model parameters, and checkpoint
  serialization/restoration.
- Only learned absolute positional embeddings and pre-normalization blocks are
  currently implemented.
- Output projection weights are not tied to token embeddings.
- There is no dropout, KV cache, quantization, batching optimization, or GPU
  acceleration yet.
- Attention uses a dense CPU reference implementation with `O(sequence^2)`
  scoring, appropriate for initial architecture validation but not large-scale
  training throughput.

## Consequences

- Alaitake now has a complete, configurable, deterministic, independently
  implemented decoder-only Transformer forward pass.
- Model components expose stable parameter ownership boundaries for the Stage 06
  training pipeline.
- Architectural dimensions remain centralized in `ModelConfig`, and component
  tests verify shape, causality, and numerical behavior against the configuration.
