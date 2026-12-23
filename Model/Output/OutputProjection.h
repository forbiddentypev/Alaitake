#pragma once

#include "Core/Numerical/DataType.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Model/Output/Logits.h"
#include "Model/Parameters/Biases/Bias.h"
#include "Model/Parameters/Initialization/ParameterInitializer.h"
#include "Model/Parameters/Weights/Weight.h"

#include <cstddef>
#include <vector>

namespace alaitake {

// Projects final hidden states of shape {batch, sequence, embeddingDimension}
// into logits of shape {batch, sequence, vocabulary}.
class OutputProjection {
public:
    static Result<OutputProjection> Create(
        std::size_t vocabularySize,
        std::size_t embeddingDimension,
        DataType dataType,
        double initializationStandardDeviation,
        ParameterInitializer& initializer);

    Result<Logits> Forward(const Tensor& hiddenStates) const;
    // Projects only the final position of each sequence.
    Result<Logits> ForwardLast(const Tensor& hiddenStates) const;

    std::size_t VocabularySize() const noexcept;
    std::size_t EmbeddingDimension() const noexcept;
    DataType Type() const noexcept;
    std::size_t ParameterCount() const noexcept;
    std::vector<const Tensor*> ParameterTensors() const;
    std::vector<Tensor*> MutableParameterTensors();

private:
    Result<Logits> Project(const Tensor& hiddenStates, bool lastOnly) const;
    OutputProjection(std::size_t vocabularySize,
                     std::size_t embeddingDimension,
                     Weight weight,
                     Bias bias);

    std::size_t mVocabularySize;
    std::size_t mEmbeddingDimension;
    Weight mWeight;
    Bias mBias;
};

}  // namespace alaitake
