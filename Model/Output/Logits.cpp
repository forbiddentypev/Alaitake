#include "Model/Output/Logits.h"

#include "Core/Numerical/DataType.h"
#include "Model/Output/Probability.h"

#include <cstddef>
#include <utility>

namespace alaitake {

Result<Logits> Logits::Create(Tensor values) {
    if (!IsFloatingDataType(values.Type())) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Logits must use Float32 or Float64"));
    }
    if (values.Shape().Rank() != 3U) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Logits must have shape {batch, sequence, vocabulary}"));
    }
    for (std::size_t axis = 0; axis < values.Shape().Rank(); ++axis) {
        if (values.Shape().Dimension(axis) == 0U) {
            return Result<Logits>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Logits dimensions must be greater than zero"));
        }
    }
    return Result<Logits>::Success(Logits(std::move(values)));
}

Logits::Logits(Tensor values)
    : mValues(std::move(values)) {}

const Tensor& Logits::Values() const noexcept {
    return mValues;
}

Tensor& Logits::MutableValues() noexcept {
    return mValues;
}

Result<Tensor> Logits::Probabilities() const {
    return ComputeSoftmaxProbabilities(mValues);
}

std::size_t Logits::BatchSize() const noexcept {
    return mValues.Shape().Dimension(0);
}

std::size_t Logits::SequenceLength() const noexcept {
    return mValues.Shape().Dimension(1);
}

std::size_t Logits::VocabularySize() const noexcept {
    return mValues.Shape().Dimension(2);
}

std::size_t Logits::NumElements() const noexcept {
    return mValues.NumElements();
}

DataType Logits::Type() const noexcept {
    return mValues.Type();
}

}  // namespace alaitake
