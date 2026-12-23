#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"

namespace alaitake {

using NumericalResult = Result<Tensor>;

// Elementwise arithmetic on two tensors with identical shape and floating type.
NumericalResult Add(const Tensor& left, const Tensor& right);
NumericalResult Multiply(const Tensor& left, const Tensor& right);

// Multiplies every element of a floating tensor by a scalar factor.
NumericalResult Scale(const Tensor& input, double factor);

// Matrix multiplication: {M, K} x {K, N} -> {M, N}.
NumericalResult MatrixMultiply(const Tensor& left, const Tensor& right);

// Dot product of two rank-1 tensors of equal length. Produces a rank-0 tensor.
NumericalResult Dot(const Tensor& left, const Tensor& right);

}  // namespace alaitake
