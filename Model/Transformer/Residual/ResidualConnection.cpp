#include "Model/Transformer/Residual/ResidualConnection.h"

#include "Core/Numerical/Operations.h"

namespace alaitake {

Result<Tensor> ResidualConnection::Apply(const Tensor& input,
                                         const Tensor& transformation) {
    return Add(input, transformation);
}

}  // namespace alaitake
