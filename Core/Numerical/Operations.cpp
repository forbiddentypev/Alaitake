#include "Core/Numerical/Operations.h"

#include <cstddef>
#include <utility>

namespace alaitake {
namespace {

Status ValidateUnaryFloating(const Tensor& input) {
    if (!IsFloatingDataType(input.Type())) {
        return Status::Failure(ErrorCode::NotSupported,
                               "Operation requires a Float32 or Float64 tensor");
    }
    return Status::Ok();
}

Status ValidateBinaryFloating(const Tensor& left, const Tensor& right) {
    if (!IsFloatingDataType(left.Type()) || !IsFloatingDataType(right.Type())) {
        return Status::Failure(ErrorCode::NotSupported,
                               "Operation requires Float32 or Float64 tensors");
    }
    if (left.Type() != right.Type()) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Tensor data types do not match");
    }
    return Status::Ok();
}

template <typename T>
NumericalResult AddTyped(const Tensor& left, const Tensor& right) {
    Result<Tensor> outputResult = Tensor::Zeros(left.Type(), left.Shape());
    if (!outputResult) {
        return NumericalResult::Failure(outputResult.Error());
    }

    Tensor output = std::move(outputResult).Value();
    const T* leftData = left.Data<T>();
    const T* rightData = right.Data<T>();
    T* outputData = output.Data<T>();
    const std::size_t count = output.NumElements();
    for (std::size_t index = 0; index < count; ++index) {
        outputData[index] = leftData[index] + rightData[index];
    }
    return NumericalResult::Success(std::move(output));
}

template <typename T>
NumericalResult MultiplyTyped(const Tensor& left, const Tensor& right) {
    Result<Tensor> outputResult = Tensor::Zeros(left.Type(), left.Shape());
    if (!outputResult) {
        return NumericalResult::Failure(outputResult.Error());
    }

    Tensor output = std::move(outputResult).Value();
    const T* leftData = left.Data<T>();
    const T* rightData = right.Data<T>();
    T* outputData = output.Data<T>();
    const std::size_t count = output.NumElements();
    for (std::size_t index = 0; index < count; ++index) {
        outputData[index] = leftData[index] * rightData[index];
    }
    return NumericalResult::Success(std::move(output));
}

template <typename T>
NumericalResult ScaleTyped(const Tensor& input, double factor) {
    Result<Tensor> outputResult = Tensor::Zeros(input.Type(), input.Shape());
    if (!outputResult) {
        return NumericalResult::Failure(outputResult.Error());
    }

    Tensor output = std::move(outputResult).Value();
    const T* inputData = input.Data<T>();
    T* outputData = output.Data<T>();
    const T typedFactor = static_cast<T>(factor);
    const std::size_t count = output.NumElements();
    for (std::size_t index = 0; index < count; ++index) {
        outputData[index] = inputData[index] * typedFactor;
    }
    return NumericalResult::Success(std::move(output));
}

template <typename T>
NumericalResult MatrixMultiplyTyped(const Tensor& left, const Tensor& right) {
    const std::size_t rows = left.Shape().Dimension(0);
    const std::size_t inner = left.Shape().Dimension(1);
    const std::size_t columns = right.Shape().Dimension(1);

    const std::size_t outputDimensions[] = {rows, columns};
    Result<TensorShape> outputShapeResult = TensorShape::Create(outputDimensions);
    if (!outputShapeResult) {
        return NumericalResult::Failure(outputShapeResult.Error());
    }

    Result<Tensor> outputResult =
        Tensor::Zeros(left.Type(), outputShapeResult.Value());
    if (!outputResult) {
        return NumericalResult::Failure(outputResult.Error());
    }

    Tensor output = std::move(outputResult).Value();
    const T* leftData = left.Data<T>();
    const T* rightData = right.Data<T>();
    T* outputData = output.Data<T>();

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t innerIndex = 0; innerIndex < inner; ++innerIndex) {
            const T leftValue = leftData[row * inner + innerIndex];
            for (std::size_t column = 0; column < columns; ++column) {
                outputData[row * columns + column] +=
                    leftValue * rightData[innerIndex * columns + column];
            }
        }
    }
    return NumericalResult::Success(std::move(output));
}

template <typename T>
NumericalResult DotTyped(const Tensor& left, const Tensor& right) {
    Result<TensorShape> scalarShapeResult =
        TensorShape::Create(std::initializer_list<std::size_t>{});
    if (!scalarShapeResult) {
        return NumericalResult::Failure(scalarShapeResult.Error());
    }

    Result<Tensor> outputResult =
        Tensor::Zeros(left.Type(), scalarShapeResult.Value());
    if (!outputResult) {
        return NumericalResult::Failure(outputResult.Error());
    }

    Tensor output = std::move(outputResult).Value();
    const T* leftData = left.Data<T>();
    const T* rightData = right.Data<T>();
    const std::size_t count = left.NumElements();

    T sum = static_cast<T>(0);
    for (std::size_t index = 0; index < count; ++index) {
        sum += leftData[index] * rightData[index];
    }
    output.Data<T>()[0] = sum;
    return NumericalResult::Success(std::move(output));
}

}  // namespace

NumericalResult Add(const Tensor& left, const Tensor& right) {
    const Status validation = ValidateBinaryFloating(left, right);
    if (!validation) {
        return NumericalResult::Failure(validation);
    }
    if (left.Shape() != right.Shape()) {
        return NumericalResult::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Tensor shapes do not match"));
    }

    switch (left.Type()) {
        case DataType::Float32:
            return AddTyped<float>(left, right);
        case DataType::Float64:
            return AddTyped<double>(left, right);
        default:
            break;
    }
    return NumericalResult::Failure(Status::Failure(
        ErrorCode::NotSupported, "Operation requires Float32 or Float64 tensors"));
}

NumericalResult Multiply(const Tensor& left, const Tensor& right) {
    const Status validation = ValidateBinaryFloating(left, right);
    if (!validation) {
        return NumericalResult::Failure(validation);
    }
    if (left.Shape() != right.Shape()) {
        return NumericalResult::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Tensor shapes do not match"));
    }

    switch (left.Type()) {
        case DataType::Float32:
            return MultiplyTyped<float>(left, right);
        case DataType::Float64:
            return MultiplyTyped<double>(left, right);
        default:
            break;
    }
    return NumericalResult::Failure(Status::Failure(
        ErrorCode::NotSupported, "Operation requires Float32 or Float64 tensors"));
}

NumericalResult Scale(const Tensor& input, double factor) {
    const Status validation = ValidateUnaryFloating(input);
    if (!validation) {
        return NumericalResult::Failure(validation);
    }

    switch (input.Type()) {
        case DataType::Float32:
            return ScaleTyped<float>(input, factor);
        case DataType::Float64:
            return ScaleTyped<double>(input, factor);
        default:
            break;
    }
    return NumericalResult::Failure(Status::Failure(
        ErrorCode::NotSupported, "Operation requires a Float32 or Float64 tensor"));
}

NumericalResult MatrixMultiply(const Tensor& left, const Tensor& right) {
    const Status validation = ValidateBinaryFloating(left, right);
    if (!validation) {
        return NumericalResult::Failure(validation);
    }
    if (left.Shape().Rank() != 2 || right.Shape().Rank() != 2) {
        return NumericalResult::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "MatrixMultiply requires rank-2 tensors"));
    }
    if (left.Shape().Dimension(1) != right.Shape().Dimension(0)) {
        return NumericalResult::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Matrix inner dimensions do not match"));
    }

    switch (left.Type()) {
        case DataType::Float32:
            return MatrixMultiplyTyped<float>(left, right);
        case DataType::Float64:
            return MatrixMultiplyTyped<double>(left, right);
        default:
            break;
    }
    return NumericalResult::Failure(Status::Failure(
        ErrorCode::NotSupported, "Operation requires Float32 or Float64 tensors"));
}

NumericalResult Dot(const Tensor& left, const Tensor& right) {
    const Status validation = ValidateBinaryFloating(left, right);
    if (!validation) {
        return NumericalResult::Failure(validation);
    }
    if (left.Shape().Rank() != 1 || right.Shape().Rank() != 1) {
        return NumericalResult::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Dot requires rank-1 tensors"));
    }
    if (left.Shape().Dimension(0) != right.Shape().Dimension(0)) {
        return NumericalResult::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Vector lengths do not match"));
    }

    switch (left.Type()) {
        case DataType::Float32:
            return DotTyped<float>(left, right);
        case DataType::Float64:
            return DotTyped<double>(left, right);
        default:
            break;
    }
    return NumericalResult::Failure(Status::Failure(
        ErrorCode::NotSupported, "Operation requires Float32 or Float64 tensors"));
}

}  // namespace alaitake
