#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Training/Gradients/ComputationalGraph.h"

#include <cstdint>
#include <optional>

namespace alaitake {

// Computes mean next-token cross-entropy over logits of shape
// {batch, sequence, vocabularySize} and target IDs of shape {batch, sequence}.
// The returned variable is a scalar whose gradient flows into logits.
// An optional ignored target excludes prompt and padding positions from both
// the mean and the gradient. At least one target must remain.
Result<Variable> CrossEntropyLoss(
    const Variable& logits, const Tensor& targets,
    std::optional<std::int64_t> ignoredTarget = std::nullopt);

}  // namespace alaitake
