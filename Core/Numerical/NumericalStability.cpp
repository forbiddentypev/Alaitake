#include "Core/Numerical/NumericalStability.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace alaitake {
namespace {

template <typename T>
Result<T> ComputeLogSumExp(std::span<const T> values) {
    if (values.empty()) {
        return Result<T>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "LogSumExp requires at least one value"));
    }

    T maximum = values[0];
    for (const T value : values) {
        if (std::isnan(value)) {
            return Result<T>::Success(std::numeric_limits<T>::quiet_NaN());
        }
        if (value > maximum) {
            maximum = value;
        }
    }

    const T positiveInfinity = std::numeric_limits<T>::infinity();
    if (maximum == positiveInfinity || maximum == -positiveInfinity) {
        return Result<T>::Success(maximum);
    }

    T sum = static_cast<T>(0);
    for (const T value : values) {
        sum += std::exp(value - maximum);
    }
    return Result<T>::Success(maximum + std::log(sum));
}

template <typename T>
Result<Tensor> SoftmaxTyped(const Tensor& input) {
    Result<Tensor> outputResult = Tensor::Zeros(input.Type(), input.Shape());
    if (!outputResult) {
        return Result<Tensor>::Failure(outputResult.Error());
    }

    Tensor output = std::move(outputResult).Value();
    const std::size_t elementCount = input.NumElements();
    if (elementCount == 0) {
        return Result<Tensor>::Success(std::move(output));
    }

    const std::size_t lastDimension =
        input.Shape().Dimension(input.Shape().Rank() - 1);
    const std::size_t sliceCount = elementCount / lastDimension;
    const T* inputData = input.Data<T>();
    T* outputData = output.Data<T>();
    const T positiveInfinity = std::numeric_limits<T>::infinity();
    const T negativeInfinity = -std::numeric_limits<T>::infinity();

    for (std::size_t slice = 0; slice < sliceCount; ++slice) {
        const T* sliceInput = inputData + slice * lastDimension;
        T* sliceOutput = outputData + slice * lastDimension;

        T maximum = sliceInput[0];
        for (std::size_t index = 0; index < lastDimension; ++index) {
            const T value = sliceInput[index];
            if (std::isnan(value)) {
                return Result<Tensor>::Failure(Status::Failure(
                    ErrorCode::InvalidArgument, "Softmax input contains NaN"));
            }
            if (value > maximum) {
                maximum = value;
            }
        }

        if (maximum == positiveInfinity) {
            return Result<Tensor>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Softmax input contains positive infinity"));
        }
        if (maximum == negativeInfinity) {
            return Result<Tensor>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Softmax input contains only negative infinity"));
        }

        T sum = static_cast<T>(0);
        for (std::size_t index = 0; index < lastDimension; ++index) {
            const T exponent = std::exp(sliceInput[index] - maximum);
            sliceOutput[index] = exponent;
            sum += exponent;
        }
        for (std::size_t index = 0; index < lastDimension; ++index) {
            sliceOutput[index] /= sum;
        }
    }

    return Result<Tensor>::Success(std::move(output));
}

}  // namespace

Result<float> LogSumExp(std::span<const float> values) {
    return ComputeLogSumExp<float>(values);
}

Result<double> LogSumExp(std::span<const double> values) {
    return ComputeLogSumExp<double>(values);
}

Result<Tensor> Softmax(const Tensor& input) {
    if (!IsFloatingDataType(input.Type())) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported, "Softmax requires a Float32 or Float64 tensor"));
    }
    if (input.Shape().Rank() < 1) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Softmax requires a tensor of rank at least 1"));
    }

    switch (input.Type()) {
        case DataType::Float32:
            return SoftmaxTyped<float>(input);
        case DataType::Float64:
            return SoftmaxTyped<double>(input);
        default:
            break;
    }
    return Result<Tensor>::Failure(Status::Failure(
        ErrorCode::NotSupported, "Softmax requires a Float32 or Float64 tensor"));
}

}  // namespace alaitake
