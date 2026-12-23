#include "Core/Numerical/Tensor.h"

#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

namespace alaitake {

Result<Tensor> Tensor::Zeros(DataType type, const TensorShape& shape) {
    const std::size_t elementSize = DataTypeSize(type);
    if (elementSize == 0) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Unsupported tensor data type"));
    }

    const std::size_t elementCount = shape.NumElements();
    if (elementCount > std::numeric_limits<std::size_t>::max() / elementSize) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::OutOfMemory, "Tensor byte size overflows addressable memory"));
    }

    try {
        switch (type) {
            case DataType::Float32:
                return Result<Tensor>::Success(
                    Tensor(type, shape, std::vector<float>(elementCount, 0.0F)));
            case DataType::Float64:
                return Result<Tensor>::Success(
                    Tensor(type, shape, std::vector<double>(elementCount, 0.0)));
            case DataType::Int32:
                return Result<Tensor>::Success(
                    Tensor(type, shape, std::vector<std::int32_t>(elementCount, 0)));
            case DataType::Int64:
                return Result<Tensor>::Success(
                    Tensor(type, shape, std::vector<std::int64_t>(elementCount, 0)));
            case DataType::UInt8:
                return Result<Tensor>::Success(
                    Tensor(type, shape, std::vector<std::uint8_t>(elementCount, 0)));
        }
    } catch (const std::bad_alloc&) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::OutOfMemory, "Tensor storage allocation failed"));
    } catch (const std::length_error&) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::OutOfMemory, "Tensor storage allocation exceeds maximum size"));
    }

    return Result<Tensor>::Failure(Status::Failure(
        ErrorCode::InvalidArgument, "Unsupported tensor data type"));
}

DataType Tensor::Type() const noexcept {
    return mType;
}

const TensorShape& Tensor::Shape() const noexcept {
    return mShape;
}

std::size_t Tensor::NumElements() const noexcept {
    return mShape.NumElements();
}

bool Tensor::IsEmpty() const noexcept {
    return NumElements() == 0;
}

bool Tensor::IsContiguous() const noexcept {
    return true;
}

Tensor::Tensor(DataType type, TensorShape shape, Storage storage)
    : mType(type), mShape(std::move(shape)), mStorage(std::move(storage)) {}

}  // namespace alaitake
