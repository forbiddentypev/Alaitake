#include "Model/Output/Probability.h"

#include "Core/Numerical/DataType.h"
#include "Core/Numerical/NumericalStability.h"

#include <cstddef>

namespace alaitake {

Result<Tensor> ComputeSoftmaxProbabilities(const Tensor& logits) {
    if (!IsFloatingDataType(logits.Type())) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Probability computation requires Float32 or Float64 logits"));
    }
    if (logits.Shape().Rank() != 3U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Logits must have shape {batch, sequence, vocabulary}"));
    }
    for (std::size_t axis = 0; axis < logits.Shape().Rank(); ++axis) {
        if (logits.Shape().Dimension(axis) == 0U) {
            return Result<Tensor>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Logits dimensions must be greater than zero"));
        }
    }
    return Softmax(logits);
}

}  // namespace alaitake
