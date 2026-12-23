#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Training/Gradients/ComputationalGraph.h"

namespace alaitake {

// Computes mean next-token cross-entropy over logits of shape
// {batch, sequence, vocabularySize} and target IDs of shape {batch, sequence}.
// The returned variable is a scalar whose gradient flows into logits.
Result<Variable> CrossEntropyLoss(const Variable& logits, const Tensor& targets);

}  // namespace alaitake
