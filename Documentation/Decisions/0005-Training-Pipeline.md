# 0005 — Training Pipeline

- Status: Accepted
- Date: 2026-12-23
- Development stage: 06 — Model Training Pipeline

## Context

Stage 06 requires a complete native C++ training pipeline that trains the actual
`AlaitakeModel` parameters initialized by `ModelFactory`, uses the same model
definition as inference, reports measurable training and validation loss, saves
and restores checkpoints, resumes interrupted runs, and behaves reproducibly
under controlled settings. Raw corpora and trained checkpoints must remain
outside Git; the test suite uses small self-authored fixtures only.

## Decision

The training pipeline lives in `Training/` as part of the `AlaitakeTraining`
static library, which links `AlaitakeCore` and `AlaitakeModel` publicly and uses
only the C++ standard library.

### Dataset Loading and Provenance

- `TextDataset` owns validated documents plus required `DatasetProvenance`
  metadata (`name`, `source`, `license`, `version`, `notes`). Empty and
  placeholder values such as `unknown`, `unspecified`, and `tbd` are rejected.
- Preprocessing optionally strips a leading UTF-8 BOM, normalizes CRLF/CR line
  endings to LF, and trims leading/trailing ASCII whitespace.
- `DatasetQualityPolicy` enforces minimum document count, minimum document
  length, minimum total characters, and a maximum duplicate document fraction.
- `TextDataset::Load` reads UTF-8 files and splits documents on blank lines.
- Datasets and checkpoints are development artifacts, not checked-in data.
  Stage 07 will require an explicitly documented corpus and license.

### Tokenization, Windows, Splits, and Batching

- `DataPipeline::Create` integrates an existing `Tokenizer` and
  `EncodeOptions`, rejects tokens outside the configured model vocabulary, and
  records the maximum encoded token ID for model compatibility checks.
- The encoded token stream is split deterministically into training and
  validation segments; validation may be disabled with fraction `0.0`.
- Fixed-length next-token windows (`sequenceLength`, `stride`, defaults to
  `sequenceLength`) produce `inputs` and shifted `targets` of shape
  `{batch, sequenceLength}` as `Int32` tensors.
- Training windows are shuffled deterministically per epoch using SplitMix64
  seeded from `shuffleSeed` and the epoch index. Validation windows are
  evaluated in their natural order.
- Partial training batches are supported when `dropLastTrainingBatch` is
  false; otherwise only complete batches are emitted.

### Differentiation and Loss

- `DifferentiableModel` binds graph leaves directly to the model-owned
  parameter tensors exposed by `AlaitakeModel::MutableParameterTensors()`. It
  mirrors the inference forward pass so gradients update the exact parameters
  used by `AlaitakeModel::Forward`; no duplicate parameter storage is created.
- `Gradients/ModelOperations.cpp` implements reverse-mode operations for
  embedding lookup, positional addition, linear projection, layer
  normalization, GELU, causal self-attention, and reusable graph internals.
- `CrossEntropyLoss` computes mean next-token cross-entropy directly from
  logits and target IDs with max-subtracted log-sum-exp stability.
- The graph remains eager reverse-mode with explicit gradient accumulation and
  zeroing; `CheckGradients` provides finite-difference validation.

### Trainer

- `Trainer::Create` validates training configuration, verifies that the data
  pipeline sequence length fits the model context length and that all token IDs
  are within the model vocabulary, and binds the model to the optimizer.
- Each step performs forward, loss, backward, global-norm clipping, AdamW
  update, gradient zeroing, and metric recording. Training stops when the
  configured `totalSteps` is reached and rejects non-finite loss or gradient
  norms.
- `EvaluateValidationLoss` computes a token-weighted mean validation loss over
  all validation batches without updating parameters.
- `Trainer::Resume` restores model parameters, AdamW configuration/moments and
  step counts, and the global step from a checkpoint. The caller supplies the
  data pipeline and learning-rate schedule for the continued run; the restored
  optimizer configuration comes from the checkpoint.

### Checkpoints

- `Checkpoint` stores model configuration, all parameter tensors in model
  order, complete `AdamWState`, and the completed global optimizer step.
- The binary format is versioned and little-endian with a magic header, tensor
  type/rank/shape/payload records, bounds checks before allocation, and an
  FNV-1a payload checksum.
- Save validates tensor layouts, finiteness, non-negative second moments, and
  step-count consistency, writes a temporary sibling file, and atomically
  renames it into place.
- Load validates checksum, version, parameter count/shape ordering, finiteness,
  and optimizer state before returning a checkpoint.

### Reproducibility and Testing

- Model initialization, shuffled batches, optimization, and validation are
  deterministic for fixed configuration, seed, and data.
- Tests in `Tests/Training/TrainingPipelineTests.cpp` cover dataset
  provenance/preprocessing/quality/loading, deterministic pipeline splits and
  batches, cross-entropy gradients, model-operation gradient checks,
  differentiable/inference forward equivalence, full-model finite-difference
  parameter gradients, end-to-end training with decreasing loss and
  measurable validation loss, gradient clipping, checkpoint round-trips,
  corrupted/truncated checkpoint rejection, exact resumed-run equivalence, and
  Float32 checkpoints.

## Consequences

- Training and inference remain coupled only through the shared model definition
  and owned parameter tensors.
- Checkpoints are self-contained for model and optimizer state but do not embed
  the data pipeline or learning-rate schedule; callers must provide matching
  training configuration and data to reproduce a run exactly.
- The cost of binding model parameters is small, and the eager graph keeps
  operations explicit and testable on CPU.
- Stage 06 validated the pipeline on a small self-authored fixture. Stage 07
  introduced the documented CC0-1.0 Alaitake-0 corpus, native dataset and
  pretraining tools, and measured training/evaluation results; see
  `Documentation/Decisions/0006-First-Trained-Model.md` and
  `Documentation/Training/Alaitake-0.md`.
