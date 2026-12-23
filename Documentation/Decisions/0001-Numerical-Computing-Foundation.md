# 0001 — Numerical Computing Foundation

- Status: Accepted
- Date: 2026-12-23
- Development stage: 02 — Numerical Computing Foundation

## Context

Alaitake requires a numerical foundation for its own model architecture and training
implementation. The foundation must:

- Be written in native C++.
- Run on CPU-only Linux x86-64, Linux ARM64, and Android ARM64 (Termux).
- Not require a GPU or a third-party numerical library.
- Report invalid shapes, unsupported types, and allocation failures explicitly.
- Remain suitable for later optional acceleration without changing model semantics.

## Decision

The numerical foundation lives under `Core/Numerical/` because all subsystems may
depend on it and it depends only on the C++ standard library.

### Tensor Representation

- `DataType` supports `Float32`, `Float64`, `Int32`, `Int64`, and `UInt8`.
- `TensorShape` describes a contiguous row-major layout and validates element-count
  and stride calculations against `std::size_t` overflow during creation.
- Multi-dimensional indices are converted to storage offsets through shape strides.
  Invalid rank or out-of-range indices are reported as `Status` failures.
- `Tensor` owns its storage through a typed `std::vector` variant. Copying duplicates
  storage, moving transfers ownership, and zero-element shapes are supported.
- Allocation byte-size overflow and allocation failure are reported as
  `ErrorCode::OutOfMemory` instead of terminating or returning a partially valid
  tensor.
- `Result<T>` carries either a produced value or an explicit `Status` failure.

### CPU Reference Operations

- Elementwise `Add` and `Multiply`, scalar `Scale`, `MatrixMultiply`, and `Dot`
  operate on `Float32` and `Float64` tensors.
- Type mismatches, shape mismatches, invalid ranks, and unsupported data types are
  explicitly rejected with `Status` error codes.
- `LogSumExp` and `Softmax` use maximum-shifted exponentials to remain stable for
  large finite inputs. Softmax supports negative-infinity masking and rejects NaN,
  positive infinity, and all-negative-infinity slices.

The scalar CPU implementation is the reference behavior. Correctness takes priority
over premature optimization at this stage.

## Optional Acceleration Investigation

No third-party numerical library or GPU backend is introduced now. Potential future
options and their status:

- **Compiler auto-vectorization:** available through Release compiler optimization with
  no dependency; the reference loops remain portable.
- **BLAS/LAPACK library:** could accelerate matrix operations later, but introduces a
  platform-dependent dependency and must remain optional.
- **Platform SIMD or GPU backends:** require isolated implementations, profiling data,
  and hardware capability detection before adoption.

Any future backend must preserve the semantics of the CPU reference implementation
and pass the same correctness tests. CPU execution must remain mandatory and complete
without optional acceleration. Accelerated backends must not introduce prohibited
languages or runtimes.

## Consequences

- All supported platforms can execute numerical operations with only a C++20 compiler
  and the standard library.
- Performance is expected to be below tuned numerical libraries; optimization is
  deferred until profiling identifies real bottlenecks.
- Future acceleration work adds an optional backend rather than replacing the CPU
  implementation.
- Numerical tests cover normal, boundary, and invalid inputs, including ownership
  behavior and allocation overflow.
