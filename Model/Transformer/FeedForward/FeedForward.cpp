#include "Model/Transformer/FeedForward/FeedForward.h"

#include "Core/Numerical/TensorShape.h"

#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

constexpr double kInverseSquareRootOfTwo = 0.70710678118654752440;

double ApplyActivation(double value, ActivationType activation) {
    switch (activation) {
        case ActivationType::Relu:
            return value > 0.0 ? value : 0.0;
        case ActivationType::Gelu:
            return 0.5 * value *
                   (1.0 + std::erf(value * kInverseSquareRootOfTwo));
    }
    return value;
}

template <typename T>
Result<Tensor> ApplyFeedForward(const Tensor& input,
                                const Tensor& upWeight,
                                const Tensor& upBias,
                                const Tensor& downWeight,
                                const Tensor& downBias,
                                std::size_t embeddingDimension,
                                std::size_t feedForwardDimension,
                                ActivationType activation,
                                std::size_t tokenCount) {
    const std::size_t hiddenDimensions[] = {
        input.Shape().Dimension(0), input.Shape().Dimension(1),
        feedForwardDimension};
    Result<TensorShape> hiddenShapeResult =
        TensorShape::Create(hiddenDimensions);
    if (!hiddenShapeResult) {
        return Result<Tensor>::Failure(hiddenShapeResult.Error());
    }
    Result<Tensor> hiddenResult =
        Tensor::Zeros(input.Type(), hiddenShapeResult.Value());
    if (!hiddenResult) {
        return Result<Tensor>::Failure(hiddenResult.Error());
    }
    Result<Tensor> outputResult =
        Tensor::Zeros(input.Type(), input.Shape());
    if (!outputResult) {
        return Result<Tensor>::Failure(outputResult.Error());
    }

    Tensor hidden = std::move(hiddenResult).Value();
    Tensor output = std::move(outputResult).Value();
    const T* inputData = input.Data<T>();
    const T* upWeightData = upWeight.Data<T>();
    const T* upBiasData = upBias.Data<T>();
    const T* downWeightData = downWeight.Data<T>();
    const T* downBiasData = downBias.Data<T>();
    T* hiddenData = hidden.Data<T>();
    T* outputData = output.Data<T>();

    for (std::size_t token = 0; token < tokenCount; ++token) {
        const T* tokenInput = inputData + token * embeddingDimension;
        T* tokenHidden = hiddenData + token * feedForwardDimension;
        for (std::size_t hiddenIndex = 0;
             hiddenIndex < feedForwardDimension;
             ++hiddenIndex) {
            double sum = static_cast<double>(upBiasData[hiddenIndex]);
            for (std::size_t inputDimension = 0;
                 inputDimension < embeddingDimension;
                 ++inputDimension) {
                sum += static_cast<double>(tokenInput[inputDimension]) *
                       static_cast<double>(
                           upWeightData[inputDimension *
                                            feedForwardDimension +
                                        hiddenIndex]);
            }
            tokenHidden[hiddenIndex] =
                static_cast<T>(ApplyActivation(sum, activation));
        }

        T* tokenOutput = outputData + token * embeddingDimension;
        for (std::size_t outputDimension = 0;
             outputDimension < embeddingDimension;
             ++outputDimension) {
            double sum =
                static_cast<double>(downBiasData[outputDimension]);
            for (std::size_t hiddenIndex = 0;
                 hiddenIndex < feedForwardDimension;
                 ++hiddenIndex) {
                sum += static_cast<double>(tokenHidden[hiddenIndex]) *
                       static_cast<double>(
                           downWeightData[hiddenIndex *
                                              embeddingDimension +
                                          outputDimension]);
            }
            tokenOutput[outputDimension] = static_cast<T>(sum);
        }
    }

    return Result<Tensor>::Success(std::move(output));
}

}  // namespace

Result<FeedForward> FeedForward::Create(
    std::size_t embeddingDimension,
    std::size_t feedForwardDimension,
    ActivationType activation,
    DataType dataType,
    double initializationStandardDeviation,
    ParameterInitializer& initializer) {
    if (embeddingDimension == 0U || feedForwardDimension == 0U) {
        return Result<FeedForward>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Feed-forward dimensions must be greater than zero"));
    }
    if (activation != ActivationType::Relu &&
        activation != ActivationType::Gelu) {
        return Result<FeedForward>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Unsupported feed-forward activation"));
    }
    if (!IsFloatingDataType(dataType)) {
        return Result<FeedForward>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Feed-forward parameters require Float32 or Float64"));
    }
    if (!std::isfinite(initializationStandardDeviation) ||
        initializationStandardDeviation < 0.0) {
        return Result<FeedForward>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Initialization standard deviation must be finite and non-negative"));
    }

    Result<TensorShape> upWeightShapeResult =
        TensorShape::Create(std::initializer_list<std::size_t>{
            embeddingDimension, feedForwardDimension});
    if (!upWeightShapeResult) {
        return Result<FeedForward>::Failure(
            upWeightShapeResult.Error());
    }
    Result<TensorShape> upBiasShapeResult =
        TensorShape::Create(
            std::initializer_list<std::size_t>{feedForwardDimension});
    if (!upBiasShapeResult) {
        return Result<FeedForward>::Failure(upBiasShapeResult.Error());
    }
    Result<TensorShape> downWeightShapeResult =
        TensorShape::Create(std::initializer_list<std::size_t>{
            feedForwardDimension, embeddingDimension});
    if (!downWeightShapeResult) {
        return Result<FeedForward>::Failure(
            downWeightShapeResult.Error());
    }
    Result<TensorShape> downBiasShapeResult =
        TensorShape::Create(
            std::initializer_list<std::size_t>{embeddingDimension});
    if (!downBiasShapeResult) {
        return Result<FeedForward>::Failure(
            downBiasShapeResult.Error());
    }

    Result<Weight> upWeightResult = initializer.CreateNormalWeight(
        upWeightShapeResult.Value(), initializationStandardDeviation,
        dataType);
    if (!upWeightResult) {
        return Result<FeedForward>::Failure(upWeightResult.Error());
    }
    Result<Bias> upBiasResult =
        initializer.CreateZeroBias(upBiasShapeResult.Value(), dataType);
    if (!upBiasResult) {
        return Result<FeedForward>::Failure(upBiasResult.Error());
    }
    Result<Weight> downWeightResult = initializer.CreateNormalWeight(
        downWeightShapeResult.Value(), initializationStandardDeviation,
        dataType);
    if (!downWeightResult) {
        return Result<FeedForward>::Failure(downWeightResult.Error());
    }
    Result<Bias> downBiasResult =
        initializer.CreateZeroBias(downBiasShapeResult.Value(), dataType);
    if (!downBiasResult) {
        return Result<FeedForward>::Failure(downBiasResult.Error());
    }

    return Result<FeedForward>::Success(FeedForward(
        embeddingDimension, feedForwardDimension, activation,
        std::move(upWeightResult).Value(),
        std::move(upBiasResult).Value(),
        std::move(downWeightResult).Value(),
        std::move(downBiasResult).Value()));
}

FeedForward::FeedForward(std::size_t embeddingDimension,
                         std::size_t feedForwardDimension,
                         ActivationType activation,
                         Weight upWeight,
                         Bias upBias,
                         Weight downWeight,
                         Bias downBias)
    : mEmbeddingDimension(embeddingDimension),
      mFeedForwardDimension(feedForwardDimension),
      mActivation(activation),
      mUpWeight(std::move(upWeight)),
      mUpBias(std::move(upBias)),
      mDownWeight(std::move(downWeight)),
      mDownBias(std::move(downBias)) {}

Result<Tensor> FeedForward::Forward(const Tensor& input) const {
    if (!IsFloatingDataType(input.Type())) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Feed-forward network requires Float32 or Float64 input"));
    }
    if (input.Type() != Type()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Feed-forward input type does not match its parameters"));
    }
    if (input.Shape().Rank() != 3U ||
        input.Shape().Dimension(2) != mEmbeddingDimension) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Feed-forward input must have shape {batch, sequence, embeddingDimension}"));
    }
    const std::size_t batchSize = input.Shape().Dimension(0);
    const std::size_t sequenceLength = input.Shape().Dimension(1);
    if (batchSize == 0U || sequenceLength == 0U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Feed-forward batches and sequences must not be empty"));
    }
    const std::size_t tokenCount = batchSize * sequenceLength;

    if (input.Type() == DataType::Float32) {
        return ApplyFeedForward<float>(
            input, mUpWeight.Values(), mUpBias.Values(),
            mDownWeight.Values(), mDownBias.Values(),
            mEmbeddingDimension, mFeedForwardDimension, mActivation,
            tokenCount);
    }
    return ApplyFeedForward<double>(
        input, mUpWeight.Values(), mUpBias.Values(),
        mDownWeight.Values(), mDownBias.Values(),
        mEmbeddingDimension, mFeedForwardDimension, mActivation,
        tokenCount);
}

std::size_t FeedForward::EmbeddingDimension() const noexcept {
    return mEmbeddingDimension;
}

std::size_t FeedForward::FeedForwardDimension() const noexcept {
    return mFeedForwardDimension;
}

ActivationType FeedForward::Activation() const noexcept {
    return mActivation;
}

DataType FeedForward::Type() const noexcept {
    return mUpWeight.Type();
}

std::size_t FeedForward::ParameterCount() const noexcept {
    return mUpWeight.ParameterCount() +
           mUpBias.ParameterCount() +
           mDownWeight.ParameterCount() +
           mDownBias.ParameterCount();
}

std::vector<const Tensor*> FeedForward::ParameterTensors() const {
    return {&mUpWeight.Values(), &mUpBias.Values(),
            &mDownWeight.Values(), &mDownBias.Values()};
}

std::vector<Tensor*> FeedForward::MutableParameterTensors() {
    return {&mUpWeight.MutableValues(), &mUpBias.MutableValues(),
            &mDownWeight.MutableValues(), &mDownBias.MutableValues()};
}

}  // namespace alaitake
