#include "Model/Parameters/Biases/Bias.h"

#include <utility>

namespace alaitake {

Result<Bias> Bias::Create(Tensor values) {
    if (!IsFloatingDataType(values.Type())) {
        return Result<Bias>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Bias values must use Float32 or Float64"));
    }
    if (values.Shape().Rank() != 1U || values.NumElements() == 0U) {
        return Result<Bias>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Bias values must be rank one with a non-zero element count"));
    }
    return Result<Bias>::Success(Bias(std::move(values)));
}

Bias::Bias(Tensor values)
    : mValues(std::move(values)) {}

const Tensor& Bias::Values() const noexcept {
    return mValues;
}

Tensor& Bias::MutableValues() noexcept {
    return mValues;
}

const TensorShape& Bias::Shape() const noexcept {
    return mValues.Shape();
}

DataType Bias::Type() const noexcept {
    return mValues.Type();
}

std::size_t Bias::ParameterCount() const noexcept {
    return mValues.NumElements();
}

}  // namespace alaitake
