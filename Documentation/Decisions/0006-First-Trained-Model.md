# 0006 — First Trained Model: Alaitake-0

- Status: Accepted
- Date: 2026-12-23
- Development stage: 07 — First Trained Model: Alaitake-0

## Context

Stage 07 requires proving that the independently implemented architecture can
learn language from random initialization without importing third-party
pretrained weights. It also requires a documented small dataset, a manageable
configuration, monitoring of training and validation behavior, diagnosis of
instability/overfitting/data issues, evaluation of next-token predictions and
generated text, and documentation of measured results. Raw corpora and
checkpoints must remain outside Git.

## Decision

### Documented Corpus and Native Tooling

- `Tools/DatasetTool.cpp` deterministically generates a self-authored synthetic
  English corpus from original templates. The corpus is licensed CC0-1.0 and
  records full provenance (`name`, `source`, `license`, `version`, `notes`)
  through `TextDataset`. The recorded run uses seed `20261223`, producing 857
  lines, 10,098 words, 57,564 bytes, and 23,452 BPE tokens.
- The generator writes newline-separated lines as a single document so newline
  bytes remain in the encoded token stream. This avoids losing line boundaries
  while `DataPipeline` still concatenates documents without an inserted
  separator. Multi-document boundary handling remains a known limitation.
- `Tools/PretrainingTool.cpp` provides native `train`, `evaluate`, and
  `generate` commands built on `TextDataset`, `Tokenizer`, `DataPipeline`,
  `AlaitakeModel`, `Trainer`, and `Checkpoint`. No Python or shell-script
  implementation is introduced.

### Checkpoint Restoration and Evaluation

- `Checkpoint::RestoreModel()` validates a loaded checkpoint, constructs an
  independent `AlaitakeModel` from the saved configuration, verifies parameter
  layout, and copies the saved parameter tensors into the model. It is used by
  `Trainer::Resume` and by the Stage 07 evaluation/generation path.
- `Trainer::TrainSteps(count)` runs a bounded number of additional steps up to
  `config.totalSteps`, allowing periodic validation without changing the
  optimization schedule or resetting trainer state.
- `Training/Validation/NextTokenEvaluation.{h,cpp}` computes token-weighted
  validation loss and top-1 next-token accuracy over all validation batches
  using the inference `AlaitakeModel::Forward` path and no autograd graph.

### Alaitake-0 Configuration

- Tokenizer: byte-level BPE, vocabulary size `384` (4 special tokens, 256 byte
  tokens, 124 merges), minimum pair frequency `2`.
- Model: Float32 decoder-only pre-normalization Transformer with learned
  absolute positional embeddings and GELU feed-forward networks; vocabulary
  `384`, embedding dimension `48`, 2 layers, 4 attention heads, feed-forward
  dimension `128`, context length `64`, initialization standard deviation
  `0.02`, initialization seed `20261223`. Parameter count: `84,544`.
- Data: sequence length `32`, stride `16`, batch size `8`, validation fraction
  `0.1`, deterministic shuffle seed `20261223`, drop-last training batches.
- Optimization: `600` steps, AdamW with learning rate `0.003`, `beta1=0.9`,
  `beta2=0.999`, epsilon `1e-8`, weight decay `0.01`; linear warmup `50` steps
  followed by cosine decay to `0.0003`; global gradient clipping norm `1.0`.
- Evaluation results and diagnostics are recorded in
  `Documentation/Training/Alaitake-0.md`,
  `Experiments/Configurations/Alaitake-0.conf`,
  `Experiments/Results/Alaitake-0-*`, and
  `Experiments/Reports/Alaitake-0.md`. Raw artifacts stayed outside Git.

## Consequences

- Alaitake-0 is trained from random initialization using only Alaitake's own
  model definition, data pipeline, optimizer, and checkpoint format.
- Validation loss fell from `5.9543` to `1.9301` and top-1 next-token accuracy
  reached `0.6379` on the synthetic validation split. Generated text reproduces
  parts of the synthetic sentence patterns but contains malformed words and
  cannot be considered general-purpose language capability.
- The final training/validation loss gap and the small templated corpus indicate
  partial memorization and limited generalization. The validation split is the
  tail of the same token stream, not held-out natural text.
- Stage 07 uses `Checkpoint::RestoreModel` plus `AlaitakeModel::Forward` as its
  inference path. Stage 08 subsequently adds the independent Runtime, model
  loader, and generation policy management; the public API remains Stage 09
  work.
