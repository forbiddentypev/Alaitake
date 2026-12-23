#include "Model/Transformer/Normalization/LayerNormalization.h"

#include "Core/Numerical/TensorShape.h"

#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

template <typename T>
Result<Tensor> NormalizeRows(const Tensor& input,
                             const Tensor& scale,
                             const Tensor& offset,
                             std::size_t embeddingDimension,
                             double epsilon) {
    Result<Tensor> outputResult = Tensor::Zeros(input.Type(), input.Shape());
    if (!outputResult) {
        return Result<Tensor>::Failure(outputResult.Error());
    }

    Tensor output = std::move(outputResult).Value();
    const T* inputData = input.Data<T>();
    const T* scaleData = scale.Data<T>();
    const T* offsetData = offset.Data<T>();
    T* outputData = output.Data<T>();
    const std::size_t rowCount = input.NumElements() / embeddingDimension;

    for (std::size_t row = 0; row < rowCount; ++row) {
        const T* rowInput = inputData + row * embeddingDimension;
        T* rowOutput = outputData + row * embeddingDimension;

        double mean = 0.0;
        for (std::size_t dimension = 0; dimension < embeddingDimension;
             ++dimension) {
            mean += static_cast<double>(rowInput[dimension]);
        }
        mean /= static_cast<double>(embeddingDimension);

        double variance = 0.0;
        for (std::size_t dimension = 0; dimension < embeddingDimension;
             ++dimension) {
            const double difference =
                static_cast<double>(rowInput[dimension]) - mean;
            variance += difference * difference;
        }
        variance /= static_cast<double>(embeddingDimension);
        const double inverseStandardDeviation =
            1.0 / std::sqrt(variance + epsilon);

        for (std::size_t dimension = 0; dimension < embeddingDimension;
             ++dimension) {
            const double normalized =
                (static_cast<double>(rowInput[dimension]) - mean) *
                inverseStandardDeviation;
            const double transformed =
                normalized * static_cast<double>(scaleData[dimension]) +
                static_cast<double>(offsetData[dimension]);
            rowOutput[dimension] = static_cast<T>(transformed);
        }
    }
    return Result<Tensor>::Success(std::move(output));
}

}  // namespace

Result<LayerNormalization> LayerNormalization::Create(
    std::size_t embeddingDimension,
    double epsilon,
    DataType dataType,
    ParameterInitializer& initializer) {
    if (embeddingDimension == 0U) {
        return Result<LayerNormalization>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Layer normalization dimension must be greater than zero"));
    }
    if (!std::isfinite(epsilon) || epsilon <= 0.0) {
        return Result<LayerNormalization>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Layer normalization epsilon must be finite and positive"));
    }

    Result<TensorShape> shapeResult =
        TensorShape::Create(std::initializer_list<std::size_t>{
            embeddingDimension});
    if (!shapeResult) {
        return Result<LayerNormalization>::Failure(shapeResult.Error());
    }
    Result<Weight> scaleResult =
        initializer.CreateOnesWeight(shapeResult.Value(), dataType);
    if (!scaleResult) {
        return Result<LayerNormalization>::Failure(scaleResult.Error());
    }
    Result<Bias> offsetResult =
        initializer.CreateZeroBias(shapeResult.Value(), dataType);
    if (!offsetResult) {
        return Result<LayerNormalization>::Failure(offsetResult.Error());
    }

    return Result<LayerNormalization>::Success(LayerNormalization(
        embeddingDimension, epsilon, std::move(scaleResult).Value(),
        std::move(offsetResult).Value()));
}

Result<Tensor> LayerNormalization::Forward(const Tensor& input) const {
    if (!IsFloatingDataType(input.Type())) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Layer normalization requires a Float32 or Float64 tensor"));
    }
    if (input.Type() != mScale.Type()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Layer normalization input and parameters data types do not match"));
    }
    if (input.Shape().Rank() == 0U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Layer normalization requires a tensor of rank at least one"));
    }
    if (input.Shape().Dimension(input.Shape().Rank() - 1U) !=
        mEmbeddingDimension) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Layer normalization final dimension does not match its parameters"));
    }

    if (mScale.Type() == DataType::Float32) {
        return NormalizeRows<float>(input, mScale.Values(), mOffset.Values(),
                                    mEmbeddingDimension, mEpsilon);
    }
    return NormalizeRows<double>(input, mScale.Values(), mOffset.Values(),
                                 mEmbeddingDimension, mEpsilon);
}

std::size_t LayerNormalization::EmbeddingDimension() const noexcept {
    return mEmbeddingDimension;
}

double LayerNormalization::Epsilon() const noexcept {
    return mEpsilon;
}

DataType LayerNormalization::Type() const noexcept {
    return mScale.Type();
}

std::size_t LayerNormalization::ParameterCount() const noexcept {
    return mScale.ParameterCount() + mOffset.ParameterCount();
}

std::vector<const Tensor*> LayerNormalization::ParameterTensors() const {
    return {&mScale.Values(), &mOffset.Values()};
}

std::vector<Tensor*> LayerNormalization::MutableParameterTensors() {
    return {&mScale.MutableValues(), &mOffset.MutableValues()};
}

LayerNormalization::LayerNormalization(std::size_t embeddingDimension,
                                       double epsilon,
                                       Weight scale,
                                       Bias offset)
    : mEmbeddingDimension(embeddingDimension),
      mEpsilon(epsilon),
      mScale(std::move(scale)),
      mOffset(std::move(offset)) {}

}  // namespace alaitake
