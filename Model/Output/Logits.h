#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"

#include <cstddef>

namespace alaitake {

// Holds vocabulary prediction scores of shape {batch, sequence, vocabulary}.
class Logits {
public:
    static Result<Logits> Create(Tensor values);

    const Tensor& Values() const noexcept;
    Tensor& MutableValues() noexcept;
    Result<Tensor> Probabilities() const;

    std::size_t BatchSize() const noexcept;
    std::size_t SequenceLength() const noexcept;
    std::size_t VocabularySize() const noexcept;
    std::size_t NumElements() const noexcept;
    DataType Type() const noexcept;

private:
    explicit Logits(Tensor values);

    Tensor mValues;
};

}  // namespace alaitake
