#include "Model/Parameters/Weights/Weight.h"

#include <utility>

namespace alaitake {

Result<Weight> Weight::Create(Tensor values) {
    if (!IsFloatingDataType(values.Type())) {
        return Result<Weight>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Weight values must use Float32 or Float64"));
    }
    if (values.Shape().Rank() == 0U || values.NumElements() == 0U) {
        return Result<Weight>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Weight values must have rank at least one and a non-zero element count"));
    }
    return Result<Weight>::Success(Weight(std::move(values)));
}

Weight::Weight(Tensor values)
    : mValues(std::move(values)) {}

const Tensor& Weight::Values() const noexcept {
    return mValues;
}

Tensor& Weight::MutableValues() noexcept {
    return mValues;
}

const TensorShape& Weight::Shape() const noexcept {
    return mValues.Shape();
}

DataType Weight::Type() const noexcept {
    return mValues.Type();
}

std::size_t Weight::ParameterCount() const noexcept {
    return mValues.NumElements();
}

}  // namespace alaitake
