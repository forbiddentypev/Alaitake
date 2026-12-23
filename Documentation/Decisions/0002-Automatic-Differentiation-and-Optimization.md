# 0002 — Automatic Differentiation and Optimization

- Status: Accepted
- Date: 2026-12-23
- Development stage: 03 — Automatic Differentiation and Optimization

## Context

Stage 03 requires Alaitake to learn from data using only its own C++ implementation.
The training foundation must:

- Build differentiable expressions from the Core tensor operations.
- Accumulate gradients and clear them explicitly.
- Validate analytical gradients against numerical finite differences.
- Update parameters with an AdamW optimizer.
- Support global-norm gradient clipping and learning-rate scheduling.
- Remain deterministic, dependency-free, and usable on CPU-only platforms.
- Keep completed work buildable while later model and training-pipeline components
  are still being implemented.

## Decision

The Stage 03 implementation lives in the `Training/` static library
(`AlaitakeTraining`) and depends on `AlaitakeCore`. The `Gradients/` directory
contains differentiation, validation, and clipping; `Optimization/` contains the
optimizer and schedule.

### Eager Computational Graph

- `Variable` wraps a shared `GraphNode`. Copying a `Variable` shares the node, and
  moving transfers the handle.
- `CreateParameter` creates a graph leaf that requires gradients. `CreateConstant`
  creates a leaf that does not. Both accept only `Float32` and `Float64` tensors.
- Operations create output nodes eagerly, recording input edges and a backward
  function only when at least one input requires a gradient.
- Supported differentiable operations are:
  - `Add`, `Subtract`, `Multiply`, `Scale`.
  - `MatrixMultiply`, `Dot`, `Sum`, and `Relu`.
- Operations reuse the validated Core numerical kernels and propagate their
  `Status` errors instead of introducing alternate shape or type semantics.
- `Variable::Backward()` performs reverse-mode differentiation of a scalar output
  by traversing the graph in reverse topological order. It seeds the output with
  1 and accumulates contributions into node gradients.
- Gradients persist across `Backward()` calls until `ZeroGradient()` is called,
  allowing explicit gradient accumulation across micro-batches. Clipping and
  optimizer updates therefore do not implicitly clear gradients.
- Mutating a value after consumers were built may invalidate backward results for
  that graph; parameter updates are performed after backward and followed by a new
  forward graph on the next step.

### Gradient Validation

- `CheckGradients` compares reverse-mode gradients with central finite differences
  for every element of every supplied parameter.
- Each numerical evaluation rebuilds the graph on cloned parameters, so original
  parameter values and gradients are not modified.
- The numerical derivative divides by the actual perturbed-value difference after
  storage conversion, which exposes an epsilon too small for the parameter's
  precision instead of silently producing a bad quotient.
- An element passes when
  `absoluteError <= absoluteTolerance + relativeTolerance * max(|analytic|, |numeric|)`.
- The report contains maximum absolute/relative error, checked element count, and
  overall pass/fail status. Invalid options, empty parameter lists, non-scalar
  outputs, and non-differentiable outputs return explicit errors.

### Optimization

- `AdamWOptimizer` implements decoupled weight decay with first and second moment
  estimates. Each parameter tracks its own update count for bias correction, while
  the optimizer reports the number of steps that updated at least one parameter.
- Gradients are never cleared by `Step()`; callers use `ZeroGradients()` after an
  update or accumulate explicitly as needed.
- Optimizer creation validates hyperparameters, rejects duplicate parameters, and
  allocates moment buffers up front, reporting allocation failures.
- `ClipGradientsByGlobalNorm` computes the L2 norm across all present gradients and
  scales them in place only when the norm exceeds `maxNorm`.
- `LearningRateScheduler` performs linear warmup followed by cosine decay from the
  initial rate to the configured minimum rate, holding the minimum at and beyond
  `totalSteps`.

### Determinism and Validation

- No randomness or threads are used in the Stage 03 implementation. Given identical
  initial values, gradients, and configuration, forward passes, backward passes,
  optimizer updates, clipping, and schedules produce identical results.
- Tests cover graph construction, forward values, analytical gradients, shared-node
  accumulation, zero-element boundaries, finite-difference validation (including
  deliberate mismatch detection and invalid inputs), AdamW recurrence against an
  independent reference, clipping behavior, scheduler rates, and an end-to-end
  deterministically trained small linear regression model.

## Limitations

- The eager graph supports only the listed floating-point operations; broadcasting
  and serialization of optimizer or graph state are not implemented yet.
- The model and full training pipeline (dataset loading, batching, checkpoints)
  remain future stages. Stage 03 proves the differentiation and optimization
  mechanisms on standalone tensors and a small mathematical model.
- `Float64` accumulation is used inside scalar reductions and optimizer updates;
  parameter and moment storage remains the parameter's declared `Float32` or
  `Float64` type.

## Consequences

- Training components can be exercised and tested before the full Model subsystem
  exists, without bypassing the architecture's eventual Training-to-Model boundary.
- Future model code can build differentiable graphs using the same public
  `Variable` operations without adding a third-party autodiff framework.
- Later training pipeline work can add data loading, loss integration, checkpoint
  serialization, and distributed execution while preserving these gradient and
  optimizer semantics.
