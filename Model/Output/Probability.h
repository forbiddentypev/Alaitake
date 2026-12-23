#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"

namespace alaitake {

// Converts logits of shape {batch, sequence, vocabulary} into normalized
// probabilities along the vocabulary dimension with numerically stable softmax.
Result<Tensor> ComputeSoftmaxProbabilities(const Tensor& logits);

}  // namespace alaitake
