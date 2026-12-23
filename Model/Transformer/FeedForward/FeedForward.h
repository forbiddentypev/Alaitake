#pragma once

#include "Core/Numerical/DataType.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Model/ModelConfig.h"
#include "Model/Parameters/Biases/Bias.h"
#include "Model/Parameters/Initialization/ParameterInitializer.h"
#include "Model/Parameters/Weights/Weight.h"

#include <cstddef>
#include <vector>

namespace alaitake {

// Two-layer position-wise feed-forward network with a configurable activation.
// Inputs and outputs have shape {batch, sequence, embeddingDimension}.
class FeedForward {
public:
    static Result<FeedForward> Create(
        std::size_t embeddingDimension,
        std::size_t feedForwardDimension,
        ActivationType activation,
        DataType dataType,
        double initializationStandardDeviation,
        ParameterInitializer& initializer);

    Result<Tensor> Forward(const Tensor& input) const;

    std::size_t EmbeddingDimension() const noexcept;
    std::size_t FeedForwardDimension() const noexcept;
    ActivationType Activation() const noexcept;
    DataType Type() const noexcept;
    std::size_t ParameterCount() const noexcept;
    std::vector<const Tensor*> ParameterTensors() const;
    std::vector<Tensor*> MutableParameterTensors();

private:
    FeedForward(std::size_t embeddingDimension,
                std::size_t feedForwardDimension,
                ActivationType activation,
                Weight upWeight,
                Bias upBias,
                Weight downWeight,
                Bias downBias);

    std::size_t mEmbeddingDimension;
    std::size_t mFeedForwardDimension;
    ActivationType mActivation;
    Weight mUpWeight;
    Bias mUpBias;
    Weight mDownWeight;
    Bias mDownBias;
};

}  // namespace alaitake
