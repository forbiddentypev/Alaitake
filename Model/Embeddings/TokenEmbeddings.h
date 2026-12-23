#pragma once

#include "Core/Numerical/DataType.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Model/Parameters/Initialization/ParameterInitializer.h"
#include "Model/Parameters/Weights/Weight.h"

#include <cstddef>
#include <vector>

namespace alaitake {

// Maps integer token IDs of shape {batch, sequence} into dense embeddings of
// shape {batch, sequence, embeddingDimension}.
class TokenEmbeddings {
public:
    static Result<TokenEmbeddings> Create(
        std::size_t vocabularySize,
        std::size_t embeddingDimension,
        DataType dataType,
        double standardDeviation,
        ParameterInitializer& initializer);

    Result<Tensor> Forward(const Tensor& tokenIds) const;

    std::size_t VocabularySize() const noexcept;
    std::size_t EmbeddingDimension() const noexcept;
    DataType Type() const noexcept;
    std::size_t ParameterCount() const noexcept;
    std::vector<const Tensor*> ParameterTensors() const;
    std::vector<Tensor*> MutableParameterTensors();

private:
    TokenEmbeddings(std::size_t vocabularySize,
                    std::size_t embeddingDimension,
                    Weight table);

    std::size_t mVocabularySize;
    std::size_t mEmbeddingDimension;
    Weight mTable;
};

}  // namespace alaitake
