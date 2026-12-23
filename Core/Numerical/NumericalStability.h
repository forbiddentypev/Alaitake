#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"

#include <span>

namespace alaitake {

// Numerically stable log(sum(exp(values))). Returns an error for empty input.
Result<float> LogSumExp(std::span<const float> values);
Result<double> LogSumExp(std::span<const double> values);

// Numerically stable softmax along the final dimension of a floating tensor.
// Empty tensors produce an empty tensor. NaN and positive infinity inputs are
// rejected; negative infinity entries are supported.
Result<Tensor> Softmax(const Tensor& input);

}  // namespace alaitake
