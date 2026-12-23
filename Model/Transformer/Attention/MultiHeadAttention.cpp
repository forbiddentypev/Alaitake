#include "Model/Transformer/Attention/MultiHeadAttention.h"

#include "Core/Numerical/TensorShape.h"
#include "Model/Transformer/Attention/SelfAttention.h"

#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

struct ProjectionParameters {
    ProjectionParameters(Weight weightValue, Bias biasValue)
        : weight(std::move(weightValue)),
          bias(std::move(biasValue)) {}

    Weight weight;
    Bias bias;
};

Result<ProjectionParameters> CreateProjection(
    const TensorShape& weightShape,
    const TensorShape& biasShape,
    DataType dataType,
    double standardDeviation,
    ParameterInitializer& initializer) {
    Result<Weight> weightResult = initializer.CreateNormalWeight(
        weightShape, standardDeviation, dataType);
    if (!weightResult) {
        return Result<ProjectionParameters>::Failure(weightResult.Error());
    }
    Result<Bias> biasResult =
        initializer.CreateZeroBias(biasShape, dataType);
    if (!biasResult) {
        return Result<ProjectionParameters>::Failure(biasResult.Error());
    }
    return Result<ProjectionParameters>::Success(ProjectionParameters(
        std::move(weightResult).Value(), std::move(biasResult).Value()));
}

template <typename T>
Result<Tensor> ProjectToEmbedding(const Tensor& input,
                                  const Tensor& weight,
                                  const Tensor& bias,
                                  std::size_t embeddingDimension,
                                  std::size_t tokenCount) {
    Result<Tensor> outputResult =
        Tensor::Zeros(input.Type(), input.Shape());
    if (!outputResult) {
        return Result<Tensor>::Failure(outputResult.Error());
    }

    Tensor output = std::move(outputResult).Value();
    const T* inputData = input.Data<T>();
    const T* weightData = weight.Data<T>();
    const T* biasData = bias.Data<T>();
    T* outputData = output.Data<T>();

    for (std::size_t token = 0; token < tokenCount; ++token) {
        const T* tokenInput = inputData + token * embeddingDimension;
        T* tokenOutput = outputData + token * embeddingDimension;
        for (std::size_t outputDimension = 0;
             outputDimension < embeddingDimension;
             ++outputDimension) {
            double sum = static_cast<double>(biasData[outputDimension]);
            for (std::size_t inputDimension = 0;
                 inputDimension < embeddingDimension;
                 ++inputDimension) {
                sum += static_cast<double>(tokenInput[inputDimension]) *
                       static_cast<double>(
                           weightData[inputDimension * embeddingDimension +
                                      outputDimension]);
            }
            tokenOutput[outputDimension] = static_cast<T>(sum);
        }
    }

    return Result<Tensor>::Success(std::move(output));
}

template <typename T>
Result<Tensor> RunAttention(const Tensor& input,
                            const Tensor& queryWeight,
                            const Tensor& queryBias,
                            const Tensor& keyWeight,
                            const Tensor& keyBias,
                            const Tensor& valueWeight,
                            const Tensor& valueBias,
                            const Tensor& outputWeight,
                            const Tensor& outputBias,
                            std::size_t embeddingDimension,
                            std::size_t headCount,
                            std::size_t tokenCount) {
    Result<Tensor> query = ProjectToEmbedding<T>(
        input, queryWeight, queryBias, embeddingDimension, tokenCount);
    if (!query) {
        return Result<Tensor>::Failure(query.Error());
    }
    Result<Tensor> key = ProjectToEmbedding<T>(
        input, keyWeight, keyBias, embeddingDimension, tokenCount);
    if (!key) {
        return Result<Tensor>::Failure(key.Error());
    }
    Result<Tensor> value = ProjectToEmbedding<T>(
        input, valueWeight, valueBias, embeddingDimension, tokenCount);
    if (!value) {
        return Result<Tensor>::Failure(value.Error());
    }
    Result<Tensor> context = SelfAttention::Forward(
        query.Value(), key.Value(), value.Value(), headCount);
    if (!context) {
        return Result<Tensor>::Failure(context.Error());
    }
    return ProjectToEmbedding<T>(
        context.Value(), outputWeight, outputBias, embeddingDimension,
        tokenCount);
}

template <typename T>
Result<Tensor> RunAttentionWithCache(
    const Tensor& input,
    const Tensor& queryWeight,
    const Tensor& queryBias,
    const Tensor& keyWeight,
    const Tensor& keyBias,
    const Tensor& valueWeight,
    const Tensor& valueBias,
    const Tensor& outputWeight,
    const Tensor& outputBias,
    Tensor& keyCache,
    Tensor& valueCache,
    std::size_t embeddingDimension,
    std::size_t headCount,
    std::size_t sequenceLength,
    std::size_t pastLength) {
    const std::size_t tokenCount = sequenceLength;
    Result<Tensor> query = ProjectToEmbedding<T>(
        input, queryWeight, queryBias, embeddingDimension, tokenCount);
    if (!query) {
        return Result<Tensor>::Failure(query.Error());
    }
    Result<Tensor> key = ProjectToEmbedding<T>(
        input, keyWeight, keyBias, embeddingDimension, tokenCount);
    if (!key) {
        return Result<Tensor>::Failure(key.Error());
    }
    Result<Tensor> value = ProjectToEmbedding<T>(
        input, valueWeight, valueBias, embeddingDimension, tokenCount);
    if (!value) {
        return Result<Tensor>::Failure(value.Error());
    }

    const T* keyProjected = key.Value().Data<T>();
    const T* valueProjected = value.Value().Data<T>();
    T* keyStorage = keyCache.Data<T>();
    T* valueStorage = valueCache.Data<T>();
    for (std::size_t position = 0; position < sequenceLength; ++position) {
        const std::size_t sourceOffset = position * embeddingDimension;
        const std::size_t destinationOffset =
            (pastLength + position) * embeddingDimension;
        for (std::size_t dimension = 0; dimension < embeddingDimension;
             ++dimension) {
            keyStorage[destinationOffset + dimension] =
                keyProjected[sourceOffset + dimension];
            valueStorage[destinationOffset + dimension] =
                valueProjected[sourceOffset + dimension];
        }
    }

    Result<Tensor> contextResult =
        Tensor::Zeros(input.Type(), input.Shape());
    if (!contextResult) {
        return Result<Tensor>::Failure(contextResult.Error());
    }
    Tensor context = std::move(contextResult).Value();
    const T* queryData = query.Value().Data<T>();
    T* contextData = context.Data<T>();

    const std::size_t headDimension = embeddingDimension / headCount;
    const double scale = 1.0 / std::sqrt(static_cast<double>(headDimension));
    std::vector<double> weights;
    try {
        weights.assign(pastLength + sequenceLength, 0.0);
    } catch (const std::bad_alloc&) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Attention score buffer allocation failed"));
    } catch (const std::length_error&) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Attention score buffer exceeds maximum size"));
    }

    for (std::size_t head = 0; head < headCount; ++head) {
        const std::size_t headOffset = head * headDimension;
        for (std::size_t queryIndex = 0; queryIndex < sequenceLength;
             ++queryIndex) {
            const std::size_t absoluteQuery = pastLength + queryIndex;
            const std::size_t queryOffset =
                queryIndex * embeddingDimension + headOffset;

            double maximumScore = 0.0;
            for (std::size_t keyIndex = 0; keyIndex <= absoluteQuery;
                 ++keyIndex) {
                const std::size_t keyOffset =
                    keyIndex * embeddingDimension + headOffset;
                double dotProduct = 0.0;
                for (std::size_t dimension = 0; dimension < headDimension;
                     ++dimension) {
                    dotProduct +=
                        static_cast<double>(queryData[queryOffset + dimension]) *
                        static_cast<double>(keyStorage[keyOffset + dimension]);
                }
                const double score = dotProduct * scale;
                weights[keyIndex] = score;
                if (keyIndex == 0U || score > maximumScore) {
                    maximumScore = score;
                }
            }

            double weightSum = 0.0;
            for (std::size_t keyIndex = 0; keyIndex <= absoluteQuery;
                 ++keyIndex) {
                const double weight =
                    std::exp(weights[keyIndex] - maximumScore);
                weights[keyIndex] = weight;
                weightSum += weight;
            }

            const std::size_t outputOffset =
                queryIndex * embeddingDimension + headOffset;
            for (std::size_t dimension = 0; dimension < headDimension;
                 ++dimension) {
                double weightedValue = 0.0;
                for (std::size_t keyIndex = 0; keyIndex <= absoluteQuery;
                     ++keyIndex) {
                    const std::size_t valueOffset =
                        keyIndex * embeddingDimension + headOffset;
                    weightedValue +=
                        weights[keyIndex] *
                        static_cast<double>(
                            valueStorage[valueOffset + dimension]);
                }
                contextData[outputOffset + dimension] =
                    static_cast<T>(weightedValue / weightSum);
            }
        }
    }

    return ProjectToEmbedding<T>(
        context, outputWeight, outputBias, embeddingDimension, tokenCount);
}

}  // namespace

Result<MultiHeadAttention> MultiHeadAttention::Create(
    std::size_t embeddingDimension,
    std::size_t headCount,
    DataType dataType,
    double initializationStandardDeviation,
    ParameterInitializer& initializer) {
    if (embeddingDimension == 0U) {
        return Result<MultiHeadAttention>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Attention embedding dimension must be greater than zero"));
    }
    if (headCount == 0U || embeddingDimension % headCount != 0U) {
        return Result<MultiHeadAttention>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Attention head count must divide the embedding dimension"));
    }
    if (!IsFloatingDataType(dataType)) {
        return Result<MultiHeadAttention>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Attention parameters require Float32 or Float64"));
    }
    if (!std::isfinite(initializationStandardDeviation) ||
        initializationStandardDeviation < 0.0) {
        return Result<MultiHeadAttention>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Initialization standard deviation must be finite and non-negative"));
    }

    Result<TensorShape> matrixShapeResult =
        TensorShape::Create(
            std::initializer_list<std::size_t>{embeddingDimension,
                                               embeddingDimension});
    if (!matrixShapeResult) {
        return Result<MultiHeadAttention>::Failure(
            matrixShapeResult.Error());
    }
    Result<TensorShape> vectorShapeResult =
        TensorShape::Create(
            std::initializer_list<std::size_t>{embeddingDimension});
    if (!vectorShapeResult) {
        return Result<MultiHeadAttention>::Failure(
            vectorShapeResult.Error());
    }

    Result<ProjectionParameters> queryResult = CreateProjection(
        matrixShapeResult.Value(), vectorShapeResult.Value(), dataType,
        initializationStandardDeviation, initializer);
    if (!queryResult) {
        return Result<MultiHeadAttention>::Failure(queryResult.Error());
    }
    Result<ProjectionParameters> keyResult = CreateProjection(
        matrixShapeResult.Value(), vectorShapeResult.Value(), dataType,
        initializationStandardDeviation, initializer);
    if (!keyResult) {
        return Result<MultiHeadAttention>::Failure(keyResult.Error());
    }
    Result<ProjectionParameters> valueResult = CreateProjection(
        matrixShapeResult.Value(), vectorShapeResult.Value(), dataType,
        initializationStandardDeviation, initializer);
    if (!valueResult) {
        return Result<MultiHeadAttention>::Failure(valueResult.Error());
    }
    Result<ProjectionParameters> outputResult = CreateProjection(
        matrixShapeResult.Value(), vectorShapeResult.Value(), dataType,
        initializationStandardDeviation, initializer);
    if (!outputResult) {
        return Result<MultiHeadAttention>::Failure(outputResult.Error());
    }

    ProjectionParameters query = std::move(queryResult).Value();
    ProjectionParameters key = std::move(keyResult).Value();
    ProjectionParameters value = std::move(valueResult).Value();
    ProjectionParameters output = std::move(outputResult).Value();
    return Result<MultiHeadAttention>::Success(MultiHeadAttention(
        embeddingDimension, headCount, std::move(query.weight),
        std::move(query.bias), std::move(key.weight),
        std::move(key.bias), std::move(value.weight),
        std::move(value.bias), std::move(output.weight),
        std::move(output.bias)));
}

MultiHeadAttention::MultiHeadAttention(
    std::size_t embeddingDimension,
    std::size_t headCount,
    Weight queryWeight,
    Bias queryBias,
    Weight keyWeight,
    Bias keyBias,
    Weight valueWeight,
    Bias valueBias,
    Weight outputWeight,
    Bias outputBias)
    : mEmbeddingDimension(embeddingDimension),
      mHeadCount(headCount),
      mQueryWeight(std::move(queryWeight)),
      mQueryBias(std::move(queryBias)),
      mKeyWeight(std::move(keyWeight)),
      mKeyBias(std::move(keyBias)),
      mValueWeight(std::move(valueWeight)),
      mValueBias(std::move(valueBias)),
      mOutputWeight(std::move(outputWeight)),
      mOutputBias(std::move(outputBias)) {}

Result<Tensor> MultiHeadAttention::Forward(const Tensor& input) const {
    if (!IsFloatingDataType(input.Type())) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Multi-head attention requires Float32 or Float64 input"));
    }
    if (input.Type() != Type()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Multi-head attention input type does not match its parameters"));
    }
    if (input.Shape().Rank() != 3U ||
        input.Shape().Dimension(2) != mEmbeddingDimension) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Multi-head attention input must have shape {batch, sequence, embeddingDimension}"));
    }
    const std::size_t batchSize = input.Shape().Dimension(0);
    const std::size_t sequenceLength = input.Shape().Dimension(1);
    if (batchSize == 0U || sequenceLength == 0U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Multi-head attention batches and sequences must not be empty"));
    }
    const std::size_t tokenCount = batchSize * sequenceLength;

    if (input.Type() == DataType::Float32) {
        return RunAttention<float>(
            input, mQueryWeight.Values(), mQueryBias.Values(),
            mKeyWeight.Values(), mKeyBias.Values(),
            mValueWeight.Values(), mValueBias.Values(),
            mOutputWeight.Values(), mOutputBias.Values(),
            mEmbeddingDimension, mHeadCount, tokenCount);
    }
    return RunAttention<double>(
        input, mQueryWeight.Values(), mQueryBias.Values(),
        mKeyWeight.Values(), mKeyBias.Values(),
        mValueWeight.Values(), mValueBias.Values(),
        mOutputWeight.Values(), mOutputBias.Values(),
        mEmbeddingDimension, mHeadCount, tokenCount);
}

Result<Tensor> MultiHeadAttention::ForwardWithCache(
    const Tensor& input,
    Tensor& keyCache,
    Tensor& valueCache,
    std::size_t pastLength) const {
    if (!IsFloatingDataType(input.Type())) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Multi-head attention requires Float32 or Float64 input"));
    }
    if (input.Type() != Type()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Multi-head attention input type does not match its parameters"));
    }
    if (input.Shape().Rank() != 3U ||
        input.Shape().Dimension(2) != mEmbeddingDimension) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Multi-head attention input must have shape {batch, sequence, embeddingDimension}"));
    }
    if (input.Shape().Dimension(0) != 1U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Cached multi-head attention supports a single sequence only"));
    }
    const std::size_t sequenceLength = input.Shape().Dimension(1);
    if (sequenceLength == 0U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Multi-head attention sequences must not be empty"));
    }
    if (keyCache.Type() != input.Type() ||
        valueCache.Type() != input.Type()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Key/value cache type must match the attention data type"));
    }
    if (keyCache.Shape().Rank() != 2U ||
        keyCache.Shape() != valueCache.Shape() ||
        keyCache.Shape().Dimension(1) != mEmbeddingDimension) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Key/value cache must have shape {capacity, embeddingDimension}"));
    }
    const std::size_t capacity = keyCache.Shape().Dimension(0);
    if (pastLength > capacity ||
        sequenceLength > capacity - pastLength) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Key/value cache capacity does not fit the requested positions"));
    }

    if (input.Type() == DataType::Float32) {
        return RunAttentionWithCache<float>(
            input, mQueryWeight.Values(), mQueryBias.Values(),
            mKeyWeight.Values(), mKeyBias.Values(),
            mValueWeight.Values(), mValueBias.Values(),
            mOutputWeight.Values(), mOutputBias.Values(),
            keyCache, valueCache, mEmbeddingDimension, mHeadCount,
            sequenceLength, pastLength);
    }
    return RunAttentionWithCache<double>(
        input, mQueryWeight.Values(), mQueryBias.Values(),
        mKeyWeight.Values(), mKeyBias.Values(),
        mValueWeight.Values(), mValueBias.Values(),
        mOutputWeight.Values(), mOutputBias.Values(),
        keyCache, valueCache, mEmbeddingDimension, mHeadCount,
        sequenceLength, pastLength);
}

std::size_t MultiHeadAttention::EmbeddingDimension() const noexcept {
    return mEmbeddingDimension;
}

std::size_t MultiHeadAttention::HeadCount() const noexcept {
    return mHeadCount;
}

DataType MultiHeadAttention::Type() const noexcept {
    return mQueryWeight.Type();
}

std::size_t MultiHeadAttention::ParameterCount() const noexcept {
    return mQueryWeight.ParameterCount() +
           mQueryBias.ParameterCount() +
           mKeyWeight.ParameterCount() +
           mKeyBias.ParameterCount() +
           mValueWeight.ParameterCount() +
           mValueBias.ParameterCount() +
           mOutputWeight.ParameterCount() +
           mOutputBias.ParameterCount();
}

std::vector<const Tensor*> MultiHeadAttention::ParameterTensors() const {
    return {&mQueryWeight.Values(), &mQueryBias.Values(),
            &mKeyWeight.Values(), &mKeyBias.Values(),
            &mValueWeight.Values(), &mValueBias.Values(),
            &mOutputWeight.Values(), &mOutputBias.Values()};
}

std::vector<Tensor*> MultiHeadAttention::MutableParameterTensors() {
    return {&mQueryWeight.MutableValues(), &mQueryBias.MutableValues(),
            &mKeyWeight.MutableValues(), &mKeyBias.MutableValues(),
            &mValueWeight.MutableValues(), &mValueBias.MutableValues(),
            &mOutputWeight.MutableValues(), &mOutputBias.MutableValues()};
}

}  // namespace alaitake
