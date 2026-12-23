#pragma once

#include "Core/Numerical/DataType.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Model/Parameters/Initialization/ParameterInitializer.h"
#include "Model/Parameters/Weights/Weight.h"

#include <cstddef>
#include <vector>

namespace alaitake {

// Adds learned absolute positional embeddings to token embeddings of shape
// {batch, sequence, embeddingDimension}.
class PositionalEmbeddings {
public:
    static Result<PositionalEmbeddings> Create(
        std::size_t contextLength,
        std::size_t embeddingDimension,
        DataType dataType,
        double standardDeviation,
        ParameterInitializer& initializer);

    Result<Tensor> Apply(const Tensor& tokenEmbeddings) const;
    Result<Tensor> Apply(const Tensor& tokenEmbeddings,
                         std::size_t positionOffset) const;

    std::size_t ContextLength() const noexcept;
    std::size_t EmbeddingDimension() const noexcept;
    DataType Type() const noexcept;
    std::size_t ParameterCount() const noexcept;
    std::vector<const Tensor*> ParameterTensors() const;
    std::vector<Tensor*> MutableParameterTensors();

private:
    PositionalEmbeddings(std::size_t contextLength,
                         std::size_t embeddingDimension,
                         Weight table);

    std::size_t mContextLength;
    std::size_t mEmbeddingDimension;
    Weight mTable;
};

}  // namespace alaitake
