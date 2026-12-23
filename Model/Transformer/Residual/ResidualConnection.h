#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"

namespace alaitake {

// Adds a transformed tensor to the residual input. Both tensors must share the
// same shape, floating-point type, and element count.
class ResidualConnection {
public:
    static Result<Tensor> Apply(const Tensor& input,
                                const Tensor& transformation);
};

}  // namespace alaitake
