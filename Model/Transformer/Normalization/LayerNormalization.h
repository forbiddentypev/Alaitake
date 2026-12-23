#pragma once

#include "Core/Numerical/DataType.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Model/Parameters/Biases/Bias.h"
#include "Model/Parameters/Initialization/ParameterInitializer.h"
#include "Model/Parameters/Weights/Weight.h"

#include <cstddef>
#include <vector>

namespace alaitake {

// Applies layer normalization over the final dimension with learnable scale
// and offset parameters.
class LayerNormalization {
public:
    static Result<LayerNormalization> Create(
        std::size_t embeddingDimension,
        double epsilon,
        DataType dataType,
        ParameterInitializer& initializer);

    Result<Tensor> Forward(const Tensor& input) const;

    std::size_t EmbeddingDimension() const noexcept;
    double Epsilon() const noexcept;
    DataType Type() const noexcept;
    std::size_t ParameterCount() const noexcept;
    std::vector<const Tensor*> ParameterTensors() const;
    std::vector<Tensor*> MutableParameterTensors();

private:
    LayerNormalization(std::size_t embeddingDimension,
                       double epsilon,
                       Weight scale,
                       Bias offset);

    std::size_t mEmbeddingDimension;
    double mEpsilon;
    Weight mScale;
    Bias mOffset;
};

}  // namespace alaitake
