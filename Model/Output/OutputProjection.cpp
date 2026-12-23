#include "Model/Output/OutputProjection.h"

#include "Core/Numerical/TensorShape.h"

#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

template <typename T>
Result<Tensor> ProjectHiddenStates(const Tensor& hiddenStates,
                                   const Tensor& weight,
                                   const Tensor& bias,
                                   std::size_t vocabularySize,
                                   std::size_t embeddingDimension) {
    const std::size_t outputDimensions[] = {
        hiddenStates.Shape().Dimension(0),
        hiddenStates.Shape().Dimension(1), vocabularySize};
    Result<TensorShape> outputShapeResult =
        TensorShape::Create(outputDimensions);
    if (!outputShapeResult) {
        return Result<Tensor>::Failure(outputShapeResult.Error());
    }
    Result<Tensor> outputResult = Tensor::Zeros(
        hiddenStates.Type(), outputShapeResult.Value());
    if (!outputResult) {
        return Result<Tensor>::Failure(outputResult.Error());
    }

    Tensor output = std::move(outputResult).Value();
    const T* hiddenData = hiddenStates.Data<T>();
    const T* weightData = weight.Data<T>();
    const T* biasData = bias.Data<T>();
    T* outputData = output.Data<T>();
    const std::size_t tokenCount =
        hiddenStates.Shape().Dimension(0) *
        hiddenStates.Shape().Dimension(1);

    for (std::size_t token = 0; token < tokenCount; ++token) {
        const T* tokenHidden =
            hiddenData + token * embeddingDimension;
        T* tokenOutput = outputData + token * vocabularySize;
        for (std::size_t tokenId = 0; tokenId < vocabularySize;
             ++tokenId) {
            double sum = static_cast<double>(biasData[tokenId]);
            for (std::size_t dimension = 0;
                 dimension < embeddingDimension; ++dimension) {
                sum +=
                    static_cast<double>(tokenHidden[dimension]) *
                    static_cast<double>(
                        weightData[dimension * vocabularySize +
                                   tokenId]);
            }
            tokenOutput[tokenId] = static_cast<T>(sum);
        }
    }

    return Result<Tensor>::Success(std::move(output));
}

}  // namespace

Result<OutputProjection> OutputProjection::Create(
    std::size_t vocabularySize,
    std::size_t embeddingDimension,
    DataType dataType,
    double initializationStandardDeviation,
    ParameterInitializer& initializer) {
    if (vocabularySize == 0U || embeddingDimension == 0U) {
        return Result<OutputProjection>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Output projection dimensions must be greater than zero"));
    }
    if (!IsFloatingDataType(dataType)) {
        return Result<OutputProjection>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Output projection parameters require Float32 or Float64"));
    }
    if (!std::isfinite(initializationStandardDeviation) ||
        initializationStandardDeviation < 0.0) {
        return Result<OutputProjection>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Initialization standard deviation must be finite and non-negative"));
    }

    Result<TensorShape> weightShapeResult =
        TensorShape::Create(std::initializer_list<std::size_t>{
            embeddingDimension, vocabularySize});
    if (!weightShapeResult) {
        return Result<OutputProjection>::Failure(
            weightShapeResult.Error());
    }
    Result<TensorShape> biasShapeResult =
        TensorShape::Create(
            std::initializer_list<std::size_t>{vocabularySize});
    if (!biasShapeResult) {
        return Result<OutputProjection>::Failure(
            biasShapeResult.Error());
    }

    Result<Weight> weightResult = initializer.CreateNormalWeight(
        weightShapeResult.Value(), initializationStandardDeviation,
        dataType);
    if (!weightResult) {
        return Result<OutputProjection>::Failure(weightResult.Error());
    }
    Result<Bias> biasResult =
        initializer.CreateZeroBias(biasShapeResult.Value(), dataType);
    if (!biasResult) {
        return Result<OutputProjection>::Failure(biasResult.Error());
    }

    return Result<OutputProjection>::Success(OutputProjection(
        vocabularySize, embeddingDimension,
        std::move(weightResult).Value(),
        std::move(biasResult).Value()));
}

OutputProjection::OutputProjection(std::size_t vocabularySize,
                                   std::size_t embeddingDimension,
                                   Weight weight,
                                   Bias bias)
    : mVocabularySize(vocabularySize),
      mEmbeddingDimension(embeddingDimension),
      mWeight(std::move(weight)),
      mBias(std::move(bias)) {}

Result<Logits> OutputProjection::Forward(
    const Tensor& hiddenStates) const {
    if (!IsFloatingDataType(hiddenStates.Type())) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Output projection requires Float32 or Float64 hidden states"));
    }
    if (hiddenStates.Type() != Type()) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Hidden state type does not match output projection parameters"));
    }
    if (hiddenStates.Shape().Rank() != 3U ||
        hiddenStates.Shape().Dimension(2) != mEmbeddingDimension) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Output projection input must have shape {batch, sequence, embeddingDimension}"));
    }
    if (hiddenStates.Shape().Dimension(0) == 0U ||
        hiddenStates.Shape().Dimension(1) == 0U) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Output projection batches and sequences must not be empty"));
    }

    if (hiddenStates.Type() == DataType::Float32) {
        Result<Tensor> logitsResult = ProjectHiddenStates<float>(
            hiddenStates, mWeight.Values(), mBias.Values(),
            mVocabularySize, mEmbeddingDimension);
        if (!logitsResult) {
            return Result<Logits>::Failure(logitsResult.Error());
        }
        return Logits::Create(std::move(logitsResult).Value());
    }
    Result<Tensor> logitsResult = ProjectHiddenStates<double>(
        hiddenStates, mWeight.Values(), mBias.Values(),
        mVocabularySize, mEmbeddingDimension);
    if (!logitsResult) {
        return Result<Logits>::Failure(logitsResult.Error());
    }
    return Logits::Create(std::move(logitsResult).Value());
}

std::size_t OutputProjection::VocabularySize() const noexcept {
    return mVocabularySize;
}

std::size_t OutputProjection::EmbeddingDimension() const noexcept {
    return mEmbeddingDimension;
}

DataType OutputProjection::Type() const noexcept {
    return mWeight.Type();
}

std::size_t OutputProjection::ParameterCount() const noexcept {
    return mWeight.ParameterCount() + mBias.ParameterCount();
}

std::vector<const Tensor*> OutputProjection::ParameterTensors() const {
    return {&mWeight.Values(), &mBias.Values()};
}

std::vector<Tensor*> OutputProjection::MutableParameterTensors() {
    return {&mWeight.MutableValues(), &mBias.MutableValues()};
}

}  // namespace alaitake
