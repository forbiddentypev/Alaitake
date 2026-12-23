#include "Model/Output/OutputProjection.h"

#include "Core/Numerical/TensorShape.h"

#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

template <typename T>
Result<Tensor> ProjectHiddenStates(const Tensor& hiddenStates,
                                   const Tensor& weight,
                                   const Tensor& bias,
                                   std::size_t vocabularySize,
                                   std::size_t embeddingDimension,
                                   bool lastOnly) {
    const std::size_t sequence = hiddenStates.Shape().Dimension(1);
    const std::size_t outputDimensions[] = {
        hiddenStates.Shape().Dimension(0),
        lastOnly ? 1U : sequence, vocabularySize};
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
    const std::size_t tokenCount = hiddenStates.Shape().Dimension(0) *
                                  (lastOnly ? 1U : sequence);
    std::vector<double> sums;
    try {
        sums.resize(vocabularySize);
    } catch (const std::bad_alloc&) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::OutOfMemory, "Output projection workspace allocation failed"));
    } catch (const std::length_error&) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::OutOfMemory, "Output projection workspace exceeds maximum size"));
    }

    for (std::size_t token = 0; token < tokenCount; ++token) {
        const std::size_t source = lastOnly ? token * sequence + sequence - 1U
                                            : token;
        const T* tokenHidden = hiddenData + source * embeddingDimension;
        T* tokenOutput = outputData + token * vocabularySize;
        for (std::size_t tokenId = 0; tokenId < vocabularySize; ++tokenId)
            sums[tokenId] = static_cast<double>(biasData[tokenId]);
        // Walk contiguous weight rows. Each output retains the original
        // double-precision accumulation order.
        for (std::size_t dimension = 0; dimension < embeddingDimension; ++dimension) {
            const double hidden = static_cast<double>(tokenHidden[dimension]);
            const T* weights = weightData + dimension * vocabularySize;
            for (std::size_t tokenId = 0; tokenId < vocabularySize; ++tokenId)
                sums[tokenId] += hidden * static_cast<double>(weights[tokenId]);
        }
        for (std::size_t tokenId = 0; tokenId < vocabularySize; ++tokenId)
            tokenOutput[tokenId] = static_cast<T>(sums[tokenId]);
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
    return Project(hiddenStates, false);
}

Result<Logits> OutputProjection::ForwardLast(
    const Tensor& hiddenStates) const {
    return Project(hiddenStates, true);
}

Result<Logits> OutputProjection::Project(
    const Tensor& hiddenStates, bool lastOnly) const {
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
            mVocabularySize, mEmbeddingDimension, lastOnly);
        if (!logitsResult) {
            return Result<Logits>::Failure(logitsResult.Error());
        }
        return Logits::Create(std::move(logitsResult).Value());
    }
    Result<Tensor> logitsResult = ProjectHiddenStates<double>(
        hiddenStates, mWeight.Values(), mBias.Values(),
        mVocabularySize, mEmbeddingDimension, lastOnly);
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
