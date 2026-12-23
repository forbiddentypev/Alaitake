#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"

#include <cstddef>

namespace alaitake {

// Computes scaled dot-product self-attention over the final embedding
// dimension. Inputs have shape {batch, sequence, embeddingDimension} and are
// split into headCount equal-sized heads. Every query position attends only to
// itself and earlier key/value positions.
class SelfAttention {
public:
    static Result<Tensor> Forward(const Tensor& query,
                                  const Tensor& key,
                                  const Tensor& value,
                                  std::size_t headCount);
};

}  // namespace alaitake
