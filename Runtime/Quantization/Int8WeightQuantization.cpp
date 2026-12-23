#include "Runtime/Quantization/Int8WeightQuantization.h"

#include "Core/Numerical/TensorShape.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

constexpr double kInt8SymmetricLimit = 127.0;
constexpr std::int64_t kInt8SymmetricMinimum = -127;
constexpr std::int64_t kInt8SymmetricMaximum = 127;

template <typename T>
double ReadValue(const T* data, std::size_t index) noexcept {
    return static_cast<double>(data[index]);
}

bool AllFinite(const Tensor& tensor) noexcept {
    if (tensor.IsTyped<float>()) {
        const float* data = tensor.Data<float>();
        for (std::size_t index = 0U; index < tensor.NumElements(); ++index) {
            if (!std::isfinite(data[index])) {
                return false;
            }
        }
        return true;
    }
    const double* data = tensor.Data<double>();
    for (std::size_t index = 0U; index < tensor.NumElements(); ++index) {
        if (!std::isfinite(data[index])) {
            return false;
        }
    }
    return true;
}

Status ValidateMatrixTensor(const Tensor& tensor) {
    if (!IsFloatingDataType(tensor.Type())) {
        return Status::Failure(
            ErrorCode::NotSupported,
            "Int8 weight quantization requires a Float32 or Float64 tensor");
    }
    if (tensor.Shape().Rank() != 2U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Int8 weight quantization requires a rank-2 matrix tensor");
    }
    if (tensor.Shape().Dimension(0) == 0U ||
        tensor.Shape().Dimension(1) == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Int8 weight quantization requires non-empty matrix dimensions");
    }
    if (!AllFinite(tensor)) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Int8 weight quantization requires finite tensor values");
    }
    return Status::Ok();
}

std::size_t CheckedProduct(std::size_t left,
                           std::size_t right,
                           bool& overflow) noexcept {
    if (left != 0U &&
        right > std::numeric_limits<std::size_t>::max() / left) {
        overflow = true;
        return 0U;
    }
    overflow = false;
    return left * right;
}

Result<QuantizedMatrix> QuantizeUnchecked(const Tensor& tensor) {
    const Status validation = ValidateMatrixTensor(tensor);
    if (!validation) {
        return Result<QuantizedMatrix>::Failure(validation);
    }
    const std::size_t rows = tensor.Shape().Dimension(0);
    const std::size_t columns = tensor.Shape().Dimension(1);
    bool overflow = false;
    const std::size_t elementCount =
        CheckedProduct(rows, columns, overflow);
    if (overflow || elementCount != tensor.NumElements()) {
        return Result<QuantizedMatrix>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Quantized matrix element count exceeds addressable memory"));
    }

    QuantizedMatrix quantized;
    quantized.rows = rows;
    quantized.columns = columns;
    quantized.originalType = tensor.Type();
    quantized.values.resize(elementCount);
    quantized.scales.resize(rows);

    const float* floatData =
        tensor.IsTyped<float>() ? tensor.Data<float>() : nullptr;
    const double* doubleData =
        tensor.IsTyped<double>() ? tensor.Data<double>() : nullptr;

    for (std::size_t row = 0U; row < rows; ++row) {
        const std::size_t rowOffset = row * columns;
        double maximumMagnitude = 0.0;
        for (std::size_t column = 0U; column < columns; ++column) {
            const std::size_t index = rowOffset + column;
            const double value =
                doubleData != nullptr
                    ? ReadValue(doubleData, index)
                    : ReadValue(floatData, index);
            maximumMagnitude = std::max(maximumMagnitude, std::fabs(value));
        }
        const double scale =
            maximumMagnitude == 0.0
                ? 0.0
                : maximumMagnitude / kInt8SymmetricLimit;
        quantized.scales[row] = scale;

        for (std::size_t column = 0U; column < columns; ++column) {
            const std::size_t index = rowOffset + column;
            std::int8_t quantizedValue = 0;
            if (scale > 0.0) {
                const double value =
                    doubleData != nullptr
                        ? ReadValue(doubleData, index)
                        : ReadValue(floatData, index);
                const double scaled = value / scale;
                const long rounded = std::lround(scaled);
                const std::int64_t clamped = std::clamp(
                    static_cast<std::int64_t>(rounded),
                    kInt8SymmetricMinimum, kInt8SymmetricMaximum);
                quantizedValue = static_cast<std::int8_t>(clamped);
            }
            quantized.values[index] = quantizedValue;
        }
    }
    return Result<QuantizedMatrix>::Success(std::move(quantized));
}

Result<Tensor> DequantizeUnchecked(const QuantizedMatrix& quantized) {
    if (quantized.originalType != DataType::Float32 &&
        quantized.originalType != DataType::Float64) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Dequantization requires Float32 or Float64 original data"));
    }
    if (quantized.rows == 0U || quantized.columns == 0U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Quantized matrix dimensions must be non-zero"));
    }
    bool overflow = false;
    const std::size_t elementCount =
        CheckedProduct(quantized.rows, quantized.columns, overflow);
    if (overflow || elementCount != quantized.values.size()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Quantized matrix value count does not match its dimensions"));
    }
    if (quantized.scales.size() != quantized.rows) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Quantized matrix scale count does not match its row count"));
    }
    for (const double scale : quantized.scales) {
        if (!std::isfinite(scale) || scale < 0.0) {
            return Result<Tensor>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Quantized matrix scales must be finite and non-negative"));
        }
    }

    const std::size_t dimensions[] = {quantized.rows, quantized.columns};
    Result<TensorShape> shapeResult = TensorShape::Create(dimensions);
    if (!shapeResult) {
        return Result<Tensor>::Failure(shapeResult.Error());
    }
    Result<Tensor> tensorResult =
        Tensor::Zeros(quantized.originalType, shapeResult.Value());
    if (!tensorResult) {
        return Result<Tensor>::Failure(tensorResult.Error());
    }
    Tensor tensor = std::move(tensorResult).Value();
    if (quantized.originalType == DataType::Float32) {
        float* data = tensor.Data<float>();
        for (std::size_t row = 0U; row < quantized.rows; ++row) {
            const double scale = quantized.scales[row];
            const std::size_t rowOffset = row * quantized.columns;
            for (std::size_t column = 0U; column < quantized.columns;
                 ++column) {
                const std::size_t index = rowOffset + column;
                data[index] = static_cast<float>(
                    static_cast<double>(quantized.values[index]) * scale);
            }
        }
    } else {
        double* data = tensor.Data<double>();
        for (std::size_t row = 0U; row < quantized.rows; ++row) {
            const double scale = quantized.scales[row];
            const std::size_t rowOffset = row * quantized.columns;
            for (std::size_t column = 0U; column < quantized.columns;
                 ++column) {
                const std::size_t index = rowOffset + column;
                data[index] = static_cast<double>(quantized.values[index]) *
                              scale;
            }
        }
    }
    return Result<Tensor>::Success(std::move(tensor));
}

Result<QuantizationErrorStats> EvaluateErrorUnchecked(
    const Tensor& original,
    const Tensor& reconstructed) {
    if (!IsFloatingDataType(original.Type()) ||
        original.Type() != reconstructed.Type()) {
        return Result<QuantizationErrorStats>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Quantization error evaluation requires matching floating tensors"));
    }
    if (!(original.Shape() == reconstructed.Shape())) {
        return Result<QuantizationErrorStats>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Quantization error evaluation requires matching tensor shapes"));
    }
    if (!AllFinite(original) || !AllFinite(reconstructed)) {
        return Result<QuantizationErrorStats>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Quantization error evaluation requires finite tensor values"));
    }

    const std::size_t count = original.NumElements();
    if (count == 0U) {
        return Result<QuantizationErrorStats>::Success(
            QuantizationErrorStats{});
    }

    const float* originalFloat =
        original.IsTyped<float>() ? original.Data<float>() : nullptr;
    const float* reconstructedFloat =
        reconstructed.IsTyped<float>() ? reconstructed.Data<float>() : nullptr;
    const double* originalDouble =
        original.IsTyped<double>() ? original.Data<double>() : nullptr;
    const double* reconstructedDouble =
        reconstructed.IsTyped<double>() ? reconstructed.Data<double>() : nullptr;

    double maximumAbsoluteError = 0.0;
    double absoluteErrorSum = 0.0;
    double squaredErrorSum = 0.0;
    double squaredOriginalSum = 0.0;
    for (std::size_t index = 0U; index < count; ++index) {
        const double originalValue =
            originalDouble != nullptr
                ? originalDouble[index]
                : ReadValue(originalFloat, index);
        const double reconstructedValue =
            reconstructedDouble != nullptr
                ? reconstructedDouble[index]
                : ReadValue(reconstructedFloat, index);
        const double difference = reconstructedValue - originalValue;
        const double absoluteDifference = std::fabs(difference);
        maximumAbsoluteError =
            std::max(maximumAbsoluteError, absoluteDifference);
        absoluteErrorSum += absoluteDifference;
        squaredErrorSum += absoluteDifference * absoluteDifference;
        squaredOriginalSum += originalValue * originalValue;
    }

    QuantizationErrorStats stats;
    stats.elements = count;
    stats.maximumAbsoluteError = maximumAbsoluteError;
    stats.meanAbsoluteError =
        absoluteErrorSum / static_cast<double>(count);
    if (squaredOriginalSum == 0.0) {
        stats.relativeFrobeniusError =
            squaredErrorSum == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    } else {
        stats.relativeFrobeniusError =
            std::sqrt(squaredErrorSum / squaredOriginalSum);
    }
    return Result<QuantizationErrorStats>::Success(stats);
}

}  // namespace

std::size_t QuantizedMatrix::StorageBytes() const noexcept {
    return values.size() * sizeof(std::int8_t) +
           scales.size() * sizeof(double);
}

Result<QuantizedMatrix> QuantizeMatrixInt8PerRow(const Tensor& tensor) {
    try {
        return QuantizeUnchecked(tensor);
    } catch (const std::bad_alloc&) {
        return Result<QuantizedMatrix>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Quantized matrix allocation failed"));
    } catch (const std::length_error&) {
        return Result<QuantizedMatrix>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Quantized matrix allocation exceeds maximum size"));
    }
}

Result<Tensor> DequantizeMatrixInt8(const QuantizedMatrix& quantized) {
    try {
        return DequantizeUnchecked(quantized);
    } catch (const std::bad_alloc&) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Dequantized matrix allocation failed"));
    } catch (const std::length_error&) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Dequantized matrix allocation exceeds maximum size"));
    }
}

Result<QuantizationErrorStats> EvaluateQuantizationError(
    const Tensor& original,
    const Tensor& reconstructed) {
    try {
        return EvaluateErrorUnchecked(original, reconstructed);
    } catch (const std::bad_alloc&) {
        return Result<QuantizationErrorStats>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Quantization error evaluation allocation failed"));
    }
}

}  // namespace alaitake
