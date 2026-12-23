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

// Projects hidden states into queries, keys, and values, applies causal
// multi-head self-attention, and projects the merged heads back to the
// embedding dimension. All inputs and outputs have shape
// {batch, sequence, embeddingDimension}.
class MultiHeadAttention {
public:
    static Result<MultiHeadAttention> Create(
        std::size_t embeddingDimension,
        std::size_t headCount,
        DataType dataType,
        double initializationStandardDeviation,
        ParameterInitializer& initializer);

    Result<Tensor> Forward(const Tensor& input) const;

    // Incremental path for a single-sequence chunk appended after pastLength
    // cached positions. Key and value caches have shape
    // {capacity, embeddingDimension}; input has shape {1, sequence, embedding}.
    Result<Tensor> ForwardWithCache(const Tensor& input,
                                    Tensor& keyCache,
                                    Tensor& valueCache,
                                    std::size_t pastLength) const;

    std::size_t EmbeddingDimension() const noexcept;
    std::size_t HeadCount() const noexcept;
    DataType Type() const noexcept;
    std::size_t ParameterCount() const noexcept;
    std::vector<const Tensor*> ParameterTensors() const;
    std::vector<Tensor*> MutableParameterTensors();

private:
    MultiHeadAttention(std::size_t embeddingDimension,
                       std::size_t headCount,
                       Weight queryWeight,
                       Bias queryBias,
                       Weight keyWeight,
                       Bias keyBias,
                       Weight valueWeight,
                       Bias valueBias,
                       Weight outputWeight,
                       Bias outputBias);

    std::size_t mEmbeddingDimension;
    std::size_t mHeadCount;
    Weight mQueryWeight;
    Bias mQueryBias;
    Weight mKeyWeight;
    Bias mKeyBias;
    Weight mValueWeight;
    Bias mValueBias;
    Weight mOutputWeight;
    Bias mOutputBias;
};

}  // namespace alaitake
