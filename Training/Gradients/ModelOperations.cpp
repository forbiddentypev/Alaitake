#include "Training/Gradients/ComputationalGraph.h"

#include "Core/Numerical/Operations.h"
#include "Core/Numerical/TensorShape.h"
#include "Model/Transformer/Attention/SelfAttention.h"
#include "Training/Gradients/GraphInternal.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

constexpr double kInverseSquareRootOfTwo = 0.70710678118654752440;
constexpr double kInverseSquareRootOfTwoPi = 0.39894228040143267794;

bool IsIntegerTokenTensor(const Tensor& tensor) noexcept {
    return tensor.IsTyped<std::int32_t>() || tensor.IsTyped<std::int64_t>();
}

std::size_t ReadTokenId(const Tensor& tokenIds, std::size_t index) {
    if (tokenIds.IsTyped<std::int32_t>()) {
        return static_cast<std::size_t>(tokenIds.Data<std::int32_t>()[index]);
    }
    return static_cast<std::size_t>(tokenIds.Data<std::int64_t>()[index]);
}

Status ValidateTokenId(const Tensor& tokenIds,
                       std::size_t index,
                       std::size_t vocabularySize) {
    if (tokenIds.IsTyped<std::int32_t>()) {
        const std::int32_t id = tokenIds.Data<std::int32_t>()[index];
        if (id < 0 || static_cast<std::uint64_t>(id) >= vocabularySize) {
            return Status::Failure(
                ErrorCode::OutOfRange,
                "Token ID is outside the embedding vocabulary range");
        }
        return Status::Ok();
    }
    const std::int64_t id = tokenIds.Data<std::int64_t>()[index];
    if (id < 0 || static_cast<std::uint64_t>(id) >= vocabularySize) {
        return Status::Failure(
            ErrorCode::OutOfRange,
            "Token ID is outside the embedding vocabulary range");
    }
    return Status::Ok();
}

template <typename ValueT>
Result<Tensor> LookupEmbeddingRows(const Tensor& table,
                                   const Tensor& tokenIds,
                                   std::size_t vocabularySize,
                                   std::size_t embeddingDimension,
                                   std::size_t batchSize,
                                   std::size_t sequenceLength) {
    const std::size_t dimensions[] = {batchSize, sequenceLength,
                                      embeddingDimension};
    Result<TensorShape> outputShape =
        TensorShape::Create(std::initializer_list<std::size_t>{
            dimensions[0], dimensions[1], dimensions[2]});
    if (!outputShape) {
        return Result<Tensor>::Failure(outputShape.Error());
    }
    Result<Tensor> outputResult =
        Tensor::Zeros(table.Type(), outputShape.Value());
    if (!outputResult) {
        return Result<Tensor>::Failure(outputResult.Error());
    }

    Tensor output = std::move(outputResult).Value();
    const ValueT* tableData = table.Data<ValueT>();
    ValueT* outputData = output.Data<ValueT>();
    const std::size_t tokenCount = batchSize * sequenceLength;
    for (std::size_t index = 0; index < tokenCount; ++index) {
        const Status rangeStatus =
            ValidateTokenId(tokenIds, index, vocabularySize);
        if (!rangeStatus) {
            return Result<Tensor>::Failure(rangeStatus);
        }
        const std::size_t row = ReadTokenId(tokenIds, index);
        const ValueT* source = tableData + row * embeddingDimension;
        ValueT* destination = outputData + index * embeddingDimension;
        for (std::size_t dimension = 0; dimension < embeddingDimension;
             ++dimension) {
            destination[dimension] = source[dimension];
        }
    }
    return Result<Tensor>::Success(std::move(output));
}

template <typename T>
Status AddEmbeddingGradient(const Tensor& outputGradient,
                            const Tensor& tokenIds,
                            std::size_t embeddingDimension,
                            Tensor& tableGradient) {
    const std::size_t tokenCount = tokenIds.NumElements();
    const T* gradientData = outputGradient.Data<T>();
    T* tableGradientData = tableGradient.Data<T>();
    for (std::size_t index = 0; index < tokenCount; ++index) {
        const std::size_t row = ReadTokenId(tokenIds, index);
        const T* source = gradientData + index * embeddingDimension;
        T* destination = tableGradientData + row * embeddingDimension;
        for (std::size_t dimension = 0; dimension < embeddingDimension;
             ++dimension) {
            destination[dimension] += source[dimension];
        }
    }
    return Status::Ok();
}

Status AccumulateEmbeddingGradient(const Tensor& outputGradient,
                                   const Tensor& tokenIds,
                                   std::size_t embeddingDimension,
                                   GraphNode* tableNode,
                                   GradientMap& gradients) {
    if (!tableNode->requiresGradient) {
        return Status::Ok();
    }
    Result<Tensor> gradientResult =
        Tensor::Zeros(tableNode->Value().Type(), tableNode->Value().Shape());
    if (!gradientResult) {
        return gradientResult.Error();
    }
    Tensor tableGradient = std::move(gradientResult).Value();
    Status status;
    if (tableGradient.IsTyped<float>()) {
        status = AddEmbeddingGradient<float>(
            outputGradient, tokenIds, embeddingDimension, tableGradient);
    } else if (tableGradient.IsTyped<double>()) {
        status = AddEmbeddingGradient<double>(
            outputGradient, tokenIds, embeddingDimension, tableGradient);
    } else {
        status = Status::Failure(
            ErrorCode::NotSupported,
            "Embedding lookup requires Float32 or Float64 tables");
    }
    if (!status) {
        return status;
    }
    return AccumulateGraphGradient(gradients, tableNode,
                                   std::move(tableGradient));
}

template <typename T>
Result<Tensor> AddPositionValues(const Tensor& tokenEmbeddings,
                                 const Tensor& positionTable,
                                 std::size_t batchSize,
                                 std::size_t sequenceLength,
                                 std::size_t embeddingDimension) {
    Result<Tensor> outputResult =
        Tensor::Zeros(tokenEmbeddings.Type(), tokenEmbeddings.Shape());
    if (!outputResult) {
        return Result<Tensor>::Failure(outputResult.Error());
    }
    Tensor output = std::move(outputResult).Value();
    const T* inputData = tokenEmbeddings.Data<T>();
    const T* positionData = positionTable.Data<T>();
    T* outputData = output.Data<T>();
    for (std::size_t batch = 0; batch < batchSize; ++batch) {
        for (std::size_t position = 0; position < sequenceLength; ++position) {
            const std::size_t tokenOffset =
                (batch * sequenceLength + position) * embeddingDimension;
            const std::size_t positionOffset = position * embeddingDimension;
            for (std::size_t dimension = 0; dimension < embeddingDimension;
                 ++dimension) {
                outputData[tokenOffset + dimension] =
                    inputData[tokenOffset + dimension] +
                    positionData[positionOffset + dimension];
            }
        }
    }
    return Result<Tensor>::Success(std::move(output));
}

template <typename T>
Status AddPositionalBackwardTyped(const Tensor& outputGradient,
                                  std::size_t batchSize,
                                  std::size_t sequenceLength,
                                  std::size_t embeddingDimension,
                                  Tensor& positionGradient) {
    const T* gradientData = outputGradient.Data<T>();
    T* positionGradientData = positionGradient.Data<T>();
    for (std::size_t batch = 0; batch < batchSize; ++batch) {
        for (std::size_t position = 0; position < sequenceLength; ++position) {
            const std::size_t tokenOffset =
                (batch * sequenceLength + position) * embeddingDimension;
            const std::size_t positionOffset = position * embeddingDimension;
            for (std::size_t dimension = 0; dimension < embeddingDimension;
                 ++dimension) {
                positionGradientData[positionOffset + dimension] +=
                    gradientData[tokenOffset + dimension];
            }
        }
    }
    return Status::Ok();
}

template <typename T>
Result<Tensor> LinearForwardTyped(const Tensor& input,
                                  const Tensor& weight,
                                  const Tensor& bias,
                                  std::size_t tokenCount,
                                  std::size_t inputDim,
                                  std::size_t outputDim) {
    const TensorShape& inputShape = input.Shape();
    const std::size_t outputDimensions[] = {
        inputShape.Dimension(0), inputShape.Dimension(1), outputDim};
    Result<TensorShape> shapeResult =
        TensorShape::Create(std::initializer_list<std::size_t>{
            outputDimensions[0], outputDimensions[1], outputDimensions[2]});
    if (!shapeResult) {
        return Result<Tensor>::Failure(shapeResult.Error());
    }
    Result<Tensor> outputResult =
        Tensor::Zeros(input.Type(), shapeResult.Value());
    if (!outputResult) {
        return Result<Tensor>::Failure(outputResult.Error());
    }
    Tensor output = std::move(outputResult).Value();
    const T* inputData = input.Data<T>();
    const T* weightData = weight.Data<T>();
    const T* biasData = bias.Data<T>();
    T* outputData = output.Data<T>();
    for (std::size_t token = 0; token < tokenCount; ++token) {
        const T* tokenInput = inputData + token * inputDim;
        T* tokenOutput = outputData + token * outputDim;
        for (std::size_t outputIndex = 0; outputIndex < outputDim;
             ++outputIndex) {
            double sum = static_cast<double>(biasData[outputIndex]);
            for (std::size_t inputIndex = 0; inputIndex < inputDim;
                 ++inputIndex) {
                sum += static_cast<double>(tokenInput[inputIndex]) *
                       static_cast<double>(
                           weightData[inputIndex * outputDim + outputIndex]);
            }
            tokenOutput[outputIndex] = static_cast<T>(sum);
        }
    }
    return Result<Tensor>::Success(std::move(output));
}

template <typename T>
Status LinearBackwardTyped(const Tensor& outputGradient,
                           const Tensor& input,
                           const Tensor& weight,
                           std::size_t tokenCount,
                           std::size_t inputDim,
                           std::size_t outputDim,
                           GraphNode* inputNode,
                           GraphNode* weightNode,
                           GraphNode* biasNode,
                           GradientMap& gradients) {
    const T* gradientData = outputGradient.Data<T>();
    const T* inputData = input.Data<T>();
    const T* weightData = weight.Data<T>();

    if (inputNode->requiresGradient) {
        Result<Tensor> inputGradientResult =
            Tensor::Zeros(input.Type(), input.Shape());
        if (!inputGradientResult) {
            return inputGradientResult.Error();
        }
        Tensor inputGradient = std::move(inputGradientResult).Value();
        T* inputGradientData = inputGradient.Data<T>();
        for (std::size_t token = 0; token < tokenCount; ++token) {
            const T* tokenGradient =
                gradientData + token * outputDim;
            T* tokenInputGradient =
                inputGradientData + token * inputDim;
            for (std::size_t inputIndex = 0; inputIndex < inputDim;
                 ++inputIndex) {
                double sum = 0.0;
                for (std::size_t outputIndex = 0; outputIndex < outputDim;
                     ++outputIndex) {
                    sum += static_cast<double>(tokenGradient[outputIndex]) *
                           static_cast<double>(
                               weightData[inputIndex * outputDim +
                                          outputIndex]);
                }
                tokenInputGradient[inputIndex] = static_cast<T>(sum);
            }
        }
        Status status = AccumulateGraphGradient(
            gradients, inputNode, std::move(inputGradient));
        if (!status) {
            return status;
        }
    }

    if (weightNode->requiresGradient) {
        Result<Tensor> weightGradientResult =
            Tensor::Zeros(weight.Type(), weight.Shape());
        if (!weightGradientResult) {
            return weightGradientResult.Error();
        }
        Tensor weightGradient = std::move(weightGradientResult).Value();
        T* weightGradientData = weightGradient.Data<T>();
        for (std::size_t token = 0; token < tokenCount; ++token) {
            const T* tokenInput = inputData + token * inputDim;
            const T* tokenGradient = gradientData + token * outputDim;
            for (std::size_t inputIndex = 0; inputIndex < inputDim;
                 ++inputIndex) {
                const double inputValue =
                    static_cast<double>(tokenInput[inputIndex]);
                for (std::size_t outputIndex = 0; outputIndex < outputDim;
                     ++outputIndex) {
                    weightGradientData[inputIndex * outputDim + outputIndex] =
                        static_cast<T>(
                            static_cast<double>(
                                weightGradientData[inputIndex * outputDim +
                                                   outputIndex]) +
                            inputValue *
                                static_cast<double>(
                                    tokenGradient[outputIndex]));
                }
            }
        }
        Status status = AccumulateGraphGradient(
            gradients, weightNode, std::move(weightGradient));
        if (!status) {
            return status;
        }
    }

    if (biasNode->requiresGradient) {
        Result<TensorShape> biasShapeResult =
            TensorShape::Create(
                std::initializer_list<std::size_t>{outputDim});
        if (!biasShapeResult) {
            return biasShapeResult.Error();
        }
        Result<Tensor> biasGradientResult =
            Tensor::Zeros(weight.Type(), biasShapeResult.Value());
        if (!biasGradientResult) {
            return biasGradientResult.Error();
        }
        Tensor biasGradient = std::move(biasGradientResult).Value();
        T* biasGradientData = biasGradient.Data<T>();
        for (std::size_t token = 0; token < tokenCount; ++token) {
            const T* tokenGradient = gradientData + token * outputDim;
            for (std::size_t outputIndex = 0; outputIndex < outputDim;
                 ++outputIndex) {
                biasGradientData[outputIndex] = static_cast<T>(
                    static_cast<double>(biasGradientData[outputIndex]) +
                    static_cast<double>(tokenGradient[outputIndex]));
            }
        }
        Status status = AccumulateGraphGradient(
            gradients, biasNode, std::move(biasGradient));
        if (!status) {
            return status;
        }
    }
    return Status::Ok();
}

template <typename T>
Result<Tensor> GeluForwardTyped(const Tensor& input) {
    Result<Tensor> outputResult = Tensor::Zeros(input.Type(), input.Shape());
    if (!outputResult) {
        return Result<Tensor>::Failure(outputResult.Error());
    }
    Tensor output = std::move(outputResult).Value();
    const T* inputData = input.Data<T>();
    T* outputData = output.Data<T>();
    const std::size_t count = input.NumElements();
    for (std::size_t index = 0; index < count; ++index) {
        const double value = static_cast<double>(inputData[index]);
        outputData[index] = static_cast<T>(
            0.5 * value *
            (1.0 + std::erf(value * kInverseSquareRootOfTwo)));
    }
    return Result<Tensor>::Success(std::move(output));
}

template <typename T>
Status GeluBackwardTyped(const Tensor& gradient,
                         const Tensor& input,
                         GraphNode* inputNode,
                         GradientMap& gradients) {
    Result<Tensor> inputGradientResult =
        Tensor::Zeros(input.Type(), input.Shape());
    if (!inputGradientResult) {
        return inputGradientResult.Error();
    }
    Tensor inputGradient = std::move(inputGradientResult).Value();
    const T* gradientData = gradient.Data<T>();
    const T* inputData = input.Data<T>();
    T* inputGradientData = inputGradient.Data<T>();
    const std::size_t count = input.NumElements();
    for (std::size_t index = 0; index < count; ++index) {
        const double value = static_cast<double>(inputData[index]);
        const double derivative =
            0.5 * (1.0 + std::erf(value * kInverseSquareRootOfTwo)) +
            value * kInverseSquareRootOfTwoPi *
                std::exp(-0.5 * value * value);
        inputGradientData[index] = static_cast<T>(
            static_cast<double>(gradientData[index]) * derivative);
    }
    return AccumulateGraphGradient(gradients, inputNode,
                                   std::move(inputGradient));
}

template <typename T>
Result<Tensor> LayerNormForwardTyped(const Tensor& input,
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
            rowOutput[dimension] = static_cast<T>(
                normalized * static_cast<double>(scaleData[dimension]) +
                static_cast<double>(offsetData[dimension]));
        }
    }
    return Result<Tensor>::Success(std::move(output));
}

template <typename T>
Status LayerNormBackwardTyped(const Tensor& outputGradient,
                              const Tensor& input,
                              const Tensor& scale,
                              std::size_t embeddingDimension,
                              double epsilon,
                              GraphNode* inputNode,
                              GraphNode* scaleNode,
                              GraphNode* offsetNode,
                              GradientMap& gradients) {
    const T* gradientData = outputGradient.Data<T>();
    const T* inputData = input.Data<T>();
    const T* scaleData = scale.Data<T>();
    const std::size_t rowCount = input.NumElements() / embeddingDimension;

    Result<TensorShape> scaleShape =
        TensorShape::Create(std::initializer_list<std::size_t>{
            embeddingDimension});
    if (!scaleShape) {
        return scaleShape.Error();
    }
    Result<Tensor> scaleGradientResult =
        Tensor::Zeros(input.Type(), scaleShape.Value());
    if (!scaleGradientResult) {
        return scaleGradientResult.Error();
    }
    Result<Tensor> offsetGradientResult =
        Tensor::Zeros(input.Type(), scaleShape.Value());
    if (!offsetGradientResult) {
        return offsetGradientResult.Error();
    }
    Result<Tensor> inputGradientResult =
        Tensor::Zeros(input.Type(), input.Shape());
    if (!inputGradientResult) {
        return inputGradientResult.Error();
    }
    Tensor scaleGradient = std::move(scaleGradientResult).Value();
    Tensor offsetGradient = std::move(offsetGradientResult).Value();
    Tensor inputGradient = std::move(inputGradientResult).Value();
    T* scaleGradientData = scaleGradient.Data<T>();
    T* offsetGradientData = offsetGradient.Data<T>();
    T* inputGradientData = inputGradient.Data<T>();

    std::vector<double> normalized(embeddingDimension, 0.0);
    std::vector<double> gHat(embeddingDimension, 0.0);
    for (std::size_t row = 0; row < rowCount; ++row) {
        const T* rowInput = inputData + row * embeddingDimension;
        const T* rowGradient = gradientData + row * embeddingDimension;
        T* rowInputGradient = inputGradientData + row * embeddingDimension;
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

        double sumGHat = 0.0;
        double sumGHatNormalized = 0.0;
        for (std::size_t dimension = 0; dimension < embeddingDimension;
             ++dimension) {
            const double normalizedValue =
                (static_cast<double>(rowInput[dimension]) - mean) *
                inverseStandardDeviation;
            normalized[dimension] = normalizedValue;
            const double gradientValue =
                static_cast<double>(rowGradient[dimension]);
            scaleGradientData[dimension] = static_cast<T>(
                static_cast<double>(scaleGradientData[dimension]) +
                gradientValue * normalizedValue);
            offsetGradientData[dimension] = static_cast<T>(
                static_cast<double>(offsetGradientData[dimension]) +
                gradientValue);
            const double currentGHat =
                gradientValue * static_cast<double>(scaleData[dimension]);
            gHat[dimension] = currentGHat;
            sumGHat += currentGHat;
            sumGHatNormalized += currentGHat * normalizedValue;
        }
        const double meanGHat =
            sumGHat / static_cast<double>(embeddingDimension);
        const double meanGHatNormalized =
            sumGHatNormalized / static_cast<double>(embeddingDimension);
        for (std::size_t dimension = 0; dimension < embeddingDimension;
             ++dimension) {
            rowInputGradient[dimension] = static_cast<T>(
                inverseStandardDeviation *
                (gHat[dimension] - meanGHat -
                 normalized[dimension] * meanGHatNormalized));
        }
    }

    if (inputNode->requiresGradient) {
        Status status = AccumulateGraphGradient(
            gradients, inputNode, std::move(inputGradient));
        if (!status) {
            return status;
        }
    }
    if (scaleNode->requiresGradient) {
        Status status = AccumulateGraphGradient(
            gradients, scaleNode, std::move(scaleGradient));
        if (!status) {
            return status;
        }
    }
    if (offsetNode->requiresGradient) {
        Status status = AccumulateGraphGradient(
            gradients, offsetNode, std::move(offsetGradient));
        if (!status) {
            return status;
        }
    }
    return Status::Ok();
}

template <typename T>
Status AttentionBackwardTyped(const Tensor& outputGradient,
                              const Tensor& query,
                              const Tensor& key,
                              const Tensor& value,
                              std::size_t batchSize,
                              std::size_t sequenceLength,
                              std::size_t embeddingDimension,
                              std::size_t headCount,
                              GraphNode* queryNode,
                              GraphNode* keyNode,
                              GraphNode* valueNode,
                              GradientMap& gradients) {
    Result<Tensor> queryGradientResult =
        Tensor::Zeros(query.Type(), query.Shape());
    if (!queryGradientResult) {
        return queryGradientResult.Error();
    }
    Result<Tensor> keyGradientResult =
        Tensor::Zeros(key.Type(), key.Shape());
    if (!keyGradientResult) {
        return keyGradientResult.Error();
    }
    Result<Tensor> valueGradientResult =
        Tensor::Zeros(value.Type(), value.Shape());
    if (!valueGradientResult) {
        return valueGradientResult.Error();
    }
    Tensor queryGradient = std::move(queryGradientResult).Value();
    Tensor keyGradient = std::move(keyGradientResult).Value();
    Tensor valueGradient = std::move(valueGradientResult).Value();

    const T* queryData = query.Data<T>();
    const T* keyData = key.Data<T>();
    const T* valueData = value.Data<T>();
    const T* gradientData = outputGradient.Data<T>();
    T* queryGradientData = queryGradient.Data<T>();
    T* keyGradientData = keyGradient.Data<T>();
    T* valueGradientData = valueGradient.Data<T>();

    const std::size_t headDimension = embeddingDimension / headCount;
    const double scale =
        1.0 / std::sqrt(static_cast<double>(headDimension));
    std::vector<double> scores(sequenceLength, 0.0);
    std::vector<double> weights(sequenceLength, 0.0);
    std::vector<double> dAlpha(sequenceLength, 0.0);

    for (std::size_t batch = 0; batch < batchSize; ++batch) {
        for (std::size_t head = 0; head < headCount; ++head) {
            const std::size_t headOffset = head * headDimension;
            for (std::size_t queryIndex = 0;
                 queryIndex < sequenceLength; ++queryIndex) {
                const std::size_t queryOffset =
                    (batch * sequenceLength + queryIndex) *
                        embeddingDimension +
                    headOffset;
                double maximumScore = 0.0;
                for (std::size_t keyIndex = 0; keyIndex <= queryIndex;
                     ++keyIndex) {
                    const std::size_t keyOffset =
                        (batch * sequenceLength + keyIndex) *
                            embeddingDimension +
                        headOffset;
                    double dotProduct = 0.0;
                    for (std::size_t dimension = 0;
                         dimension < headDimension; ++dimension) {
                        dotProduct +=
                            static_cast<double>(
                                queryData[queryOffset + dimension]) *
                            static_cast<double>(
                                keyData[keyOffset + dimension]);
                    }
                    const double score = dotProduct * scale;
                    scores[keyIndex] = score;
                    if (keyIndex == 0U || score > maximumScore) {
                        maximumScore = score;
                    }
                }
                double weightSum = 0.0;
                for (std::size_t keyIndex = 0; keyIndex <= queryIndex;
                     ++keyIndex) {
                    const double weight =
                        std::exp(scores[keyIndex] - maximumScore);
                    weights[keyIndex] = weight;
                    weightSum += weight;
                }
                for (std::size_t keyIndex = 0; keyIndex <= queryIndex;
                     ++keyIndex) {
                    weights[keyIndex] /= weightSum;
                }

                const T* outputGradientRow =
                    gradientData + queryOffset;
                double weightedGradientSum = 0.0;
                for (std::size_t keyIndex = 0; keyIndex <= queryIndex;
                     ++keyIndex) {
                    const std::size_t valueOffset =
                        (batch * sequenceLength + keyIndex) *
                            embeddingDimension +
                        headOffset;
                    double dotProduct = 0.0;
                    for (std::size_t dimension = 0;
                         dimension < headDimension; ++dimension) {
                        dotProduct +=
                            static_cast<double>(
                                outputGradientRow[dimension]) *
                            static_cast<double>(
                                valueData[valueOffset + dimension]);
                    }
                    dAlpha[keyIndex] = dotProduct;
                    weightedGradientSum += weights[keyIndex] * dotProduct;
                }

                for (std::size_t keyIndex = 0; keyIndex <= queryIndex;
                     ++keyIndex) {
                    const std::size_t keyOffset =
                        (batch * sequenceLength + keyIndex) *
                            embeddingDimension +
                        headOffset;
                    const double dScore =
                        weights[keyIndex] *
                        (dAlpha[keyIndex] - weightedGradientSum);
                    const double scaledDScore = dScore * scale;
                    for (std::size_t dimension = 0;
                         dimension < headDimension; ++dimension) {
                        const double keyValue =
                            static_cast<double>(
                                keyData[keyOffset + dimension]);
                        const double queryValue =
                            static_cast<double>(
                                queryData[queryOffset + dimension]);
                        queryGradientData[queryOffset + dimension] =
                            static_cast<T>(
                                static_cast<double>(
                                    queryGradientData[queryOffset +
                                                      dimension]) +
                                scaledDScore * keyValue);
                        keyGradientData[keyOffset + dimension] =
                            static_cast<T>(
                                static_cast<double>(
                                    keyGradientData[keyOffset + dimension]) +
                                scaledDScore * queryValue);
                        valueGradientData[keyOffset + dimension] =
                            static_cast<T>(
                                static_cast<double>(
                                    valueGradientData[keyOffset +
                                                      dimension]) +
                                weights[keyIndex] *
                                    static_cast<double>(
                                        outputGradientRow[dimension]));
                    }
                }
            }
        }
    }

    if (queryNode->requiresGradient) {
        Status status = AccumulateGraphGradient(
            gradients, queryNode, std::move(queryGradient));
        if (!status) {
            return status;
        }
    }
    if (keyNode->requiresGradient) {
        Status status = AccumulateGraphGradient(
            gradients, keyNode, std::move(keyGradient));
        if (!status) {
            return status;
        }
    }
    if (valueNode->requiresGradient) {
        Status status = AccumulateGraphGradient(
            gradients, valueNode, std::move(valueGradient));
        if (!status) {
            return status;
        }
    }
    return Status::Ok();
}

}  // namespace

Result<Variable> EmbeddingLookup(const Variable& table,
                                 const Tensor& tokenIds) {
    GraphNode* tableNode = AutodiffAccess::Node(table);
    const Tensor& tableValue = tableNode->Value();
    if (!IsFloatingDataType(tableValue.Type())) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Embedding lookup requires a Float32 or Float64 table"));
    }
    if (!IsIntegerTokenTensor(tokenIds)) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Embedding lookup token IDs must be an Int32 or Int64 tensor"));
    }
    if (tableValue.Shape().Rank() != 2U || tokenIds.Shape().Rank() != 2U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Embedding lookup requires rank-2 table and rank-2 token IDs"));
    }
    const std::size_t vocabularySize = tableValue.Shape().Dimension(0);
    const std::size_t embeddingDimension = tableValue.Shape().Dimension(1);
    const std::size_t batchSize = tokenIds.Shape().Dimension(0);
    const std::size_t sequenceLength = tokenIds.Shape().Dimension(1);
    if (vocabularySize == 0U || embeddingDimension == 0U ||
        batchSize == 0U || sequenceLength == 0U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Embedding lookup dimensions must be greater than zero"));
    }

    Result<Tensor> valueResult =
        tableValue.Type() == DataType::Float32
            ? LookupEmbeddingRows<float>(
                  tableValue, tokenIds, vocabularySize, embeddingDimension,
                  batchSize, sequenceLength)
            : LookupEmbeddingRows<double>(
                  tableValue, tokenIds, vocabularySize, embeddingDimension,
                  batchSize, sequenceLength);
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> tableShared =
        AutodiffAccess::SharedNode(table);
    Tensor tokenIdsCopy = tokenIds;
    BackwardFunction backward =
        [tableShared, tokenIdsCopy, embeddingDimension](
            const Tensor& gradient, GradientMap& gradients) -> Status {
        return AccumulateEmbeddingGradient(
            gradient, tokenIdsCopy, embeddingDimension,
            tableShared.get(), gradients);
    };
    return MakeOperation(std::move(valueResult).Value(), {tableShared},
                         std::move(backward));
}

Result<Variable> AddPositional(const Variable& tokenEmbeddings,
                               const Variable& positionalTable) {
    GraphNode* tokenNode = AutodiffAccess::Node(tokenEmbeddings);
    GraphNode* positionNode = AutodiffAccess::Node(positionalTable);
    const Tensor& tokenValue = tokenNode->Value();
    const Tensor& positionValue = positionNode->Value();
    if (!IsFloatingDataType(tokenValue.Type()) ||
        !IsFloatingDataType(positionValue.Type())) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Positional addition requires Float32 or Float64 tensors"));
    }
    if (tokenValue.Type() != positionValue.Type()) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token and positional embeddings data types must match"));
    }
    if (tokenValue.Shape().Rank() != 3U ||
        positionValue.Shape().Rank() != 2U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Positional addition requires {batch, sequence, dimension} embeddings and a rank-2 position table"));
    }
    const std::size_t batchSize = tokenValue.Shape().Dimension(0);
    const std::size_t sequenceLength = tokenValue.Shape().Dimension(1);
    const std::size_t embeddingDimension = tokenValue.Shape().Dimension(2);
    const std::size_t contextLength = positionValue.Shape().Dimension(0);
    if (batchSize == 0U || sequenceLength == 0U ||
        embeddingDimension == 0U || contextLength == 0U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Positional addition dimensions must be greater than zero"));
    }
    if (embeddingDimension != positionValue.Shape().Dimension(1)) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Positional table dimension does not match token embeddings"));
    }
    if (sequenceLength > contextLength) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Sequence length exceeds the positional table context length"));
    }

    Result<Tensor> valueResult =
        tokenValue.Type() == DataType::Float32
            ? AddPositionValues<float>(
                  tokenValue, positionValue, batchSize, sequenceLength,
                  embeddingDimension)
            : AddPositionValues<double>(
                  tokenValue, positionValue, batchSize, sequenceLength,
                  embeddingDimension);
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> tokenShared =
        AutodiffAccess::SharedNode(tokenEmbeddings);
    std::shared_ptr<GraphNode> positionShared =
        AutodiffAccess::SharedNode(positionalTable);
    BackwardFunction backward =
        [tokenShared, positionShared, batchSize, sequenceLength,
         embeddingDimension, contextLength](
            const Tensor& gradient, GradientMap& gradients) -> Status {
        Status tokenStatus = AccumulateGraphGradient(
            gradients, tokenShared.get(), gradient);
        if (!tokenStatus) {
            return tokenStatus;
        }
        if (!positionShared->requiresGradient) {
            return Status::Ok();
        }
        Result<TensorShape> shapeResult =
            TensorShape::Create(std::initializer_list<std::size_t>{
                contextLength, embeddingDimension});
        if (!shapeResult) {
            return shapeResult.Error();
        }
        Result<Tensor> positionGradientResult =
            Tensor::Zeros(positionShared->Value().Type(),
                          shapeResult.Value());
        if (!positionGradientResult) {
            return positionGradientResult.Error();
        }
        Tensor positionGradient = std::move(positionGradientResult).Value();
        Status status;
        if (positionGradient.IsTyped<float>()) {
            status = AddPositionalBackwardTyped<float>(
                gradient, batchSize, sequenceLength, embeddingDimension,
                positionGradient);
        } else {
            status = AddPositionalBackwardTyped<double>(
                gradient, batchSize, sequenceLength, embeddingDimension,
                positionGradient);
        }
        if (!status) {
            return status;
        }
        return AccumulateGraphGradient(gradients, positionShared.get(),
                                       std::move(positionGradient));
    };
    return MakeOperation(std::move(valueResult).Value(),
                         {tokenShared, positionShared}, std::move(backward));
}

Result<Variable> Linear(const Variable& input,
                        const Variable& weight,
                        const Variable& bias) {
    GraphNode* inputNode = AutodiffAccess::Node(input);
    GraphNode* weightNode = AutodiffAccess::Node(weight);
    GraphNode* biasNode = AutodiffAccess::Node(bias);
    const Tensor& inputValue = inputNode->Value();
    const Tensor& weightValue = weightNode->Value();
    const Tensor& biasValue = biasNode->Value();
    if (!IsFloatingDataType(inputValue.Type()) ||
        !IsFloatingDataType(weightValue.Type()) ||
        !IsFloatingDataType(biasValue.Type())) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Linear operation requires Float32 or Float64 tensors"));
    }
    if (inputValue.Type() != weightValue.Type() ||
        inputValue.Type() != biasValue.Type()) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Linear input, weight, and bias data types must match"));
    }
    if (inputValue.Shape().Rank() != 3U ||
        weightValue.Shape().Rank() != 2U ||
        biasValue.Shape().Rank() != 1U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Linear requires {batch, sequence, input} input, {input, output} weight, and {output} bias"));
    }
    const std::size_t batchSize = inputValue.Shape().Dimension(0);
    const std::size_t sequenceLength = inputValue.Shape().Dimension(1);
    const std::size_t inputDim = inputValue.Shape().Dimension(2);
    const std::size_t weightInputDim = weightValue.Shape().Dimension(0);
    const std::size_t outputDim = weightValue.Shape().Dimension(1);
    const std::size_t biasDim = biasValue.Shape().Dimension(0);
    if (batchSize == 0U || sequenceLength == 0U || inputDim == 0U ||
        outputDim == 0U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Linear dimensions must be greater than zero"));
    }
    if (weightInputDim != inputDim || biasDim != outputDim) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Linear weight or bias dimensions do not match the input"));
    }
    const std::size_t tokenCount = batchSize * sequenceLength;

    Result<Tensor> valueResult =
        inputValue.Type() == DataType::Float32
            ? LinearForwardTyped<float>(inputValue, weightValue, biasValue,
                                        tokenCount, inputDim, outputDim)
            : LinearForwardTyped<double>(inputValue, weightValue, biasValue,
                                         tokenCount, inputDim, outputDim);
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> inputShared =
        AutodiffAccess::SharedNode(input);
    std::shared_ptr<GraphNode> weightShared =
        AutodiffAccess::SharedNode(weight);
    std::shared_ptr<GraphNode> biasShared =
        AutodiffAccess::SharedNode(bias);
    BackwardFunction backward =
        [inputShared, weightShared, biasShared, tokenCount, inputDim,
         outputDim](const Tensor& gradient,
                    GradientMap& gradients) -> Status {
        if (gradient.IsTyped<float>()) {
            return LinearBackwardTyped<float>(
                gradient, inputShared->Value(), weightShared->Value(),
                tokenCount, inputDim, outputDim, inputShared.get(),
                weightShared.get(), biasShared.get(), gradients);
        }
        if (gradient.IsTyped<double>()) {
            return LinearBackwardTyped<double>(
                gradient, inputShared->Value(), weightShared->Value(),
                tokenCount, inputDim, outputDim, inputShared.get(),
                weightShared.get(), biasShared.get(), gradients);
        }
        return Status::Failure(
            ErrorCode::NotSupported,
            "Linear gradients require Float32 or Float64 tensors");
    };
    return MakeOperation(std::move(valueResult).Value(),
                         {inputShared, weightShared, biasShared},
                         std::move(backward));
}

Result<Variable> Gelu(const Variable& input) {
    GraphNode* inputNode = AutodiffAccess::Node(input);
    const Tensor& inputValue = inputNode->Value();
    if (!IsFloatingDataType(inputValue.Type())) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "GELU requires a Float32 or Float64 tensor"));
    }
    Result<Tensor> valueResult =
        inputValue.Type() == DataType::Float32
            ? GeluForwardTyped<float>(inputValue)
            : GeluForwardTyped<double>(inputValue);
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }
    std::shared_ptr<GraphNode> inputShared =
        AutodiffAccess::SharedNode(input);
    BackwardFunction backward =
        [inputShared](const Tensor& gradient,
                      GradientMap& gradients) -> Status {
        if (gradient.IsTyped<float>()) {
            return GeluBackwardTyped<float>(
                gradient, inputShared->Value(), inputShared.get(), gradients);
        }
        if (gradient.IsTyped<double>()) {
            return GeluBackwardTyped<double>(
                gradient, inputShared->Value(), inputShared.get(), gradients);
        }
        return Status::Failure(
            ErrorCode::NotSupported,
            "GELU gradients require Float32 or Float64 tensors");
    };
    return MakeOperation(std::move(valueResult).Value(), {inputShared},
                         std::move(backward));
}

Result<Variable> LayerNorm(const Variable& input,
                           const Variable& scale,
                           const Variable& offset,
                           double epsilon) {
    GraphNode* inputNode = AutodiffAccess::Node(input);
    GraphNode* scaleNode = AutodiffAccess::Node(scale);
    GraphNode* offsetNode = AutodiffAccess::Node(offset);
    const Tensor& inputValue = inputNode->Value();
    const Tensor& scaleValue = scaleNode->Value();
    const Tensor& offsetValue = offsetNode->Value();
    if (!std::isfinite(epsilon) || epsilon <= 0.0) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Layer normalization epsilon must be finite and positive"));
    }
    if (!IsFloatingDataType(inputValue.Type()) ||
        !IsFloatingDataType(scaleValue.Type()) ||
        !IsFloatingDataType(offsetValue.Type())) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Layer normalization requires Float32 or Float64 tensors"));
    }
    if (inputValue.Type() != scaleValue.Type() ||
        inputValue.Type() != offsetValue.Type()) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Layer normalization input, scale, and offset types must match"));
    }
    if (inputValue.Shape().Rank() == 0U ||
        scaleValue.Shape().Rank() != 1U ||
        offsetValue.Shape().Rank() != 1U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Layer normalization requires a non-scalar input and rank-1 scale and offset"));
    }
    const std::size_t embeddingDimension =
        inputValue.Shape().Dimension(inputValue.Shape().Rank() - 1U);
    if (embeddingDimension == 0U ||
        scaleValue.Shape().Dimension(0) != embeddingDimension ||
        offsetValue.Shape().Dimension(0) != embeddingDimension) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Layer normalization parameter dimensions do not match the input"));
    }

    Result<Tensor> valueResult =
        inputValue.Type() == DataType::Float32
            ? LayerNormForwardTyped<float>(
                  inputValue, scaleValue, offsetValue, embeddingDimension,
                  epsilon)
            : LayerNormForwardTyped<double>(
                  inputValue, scaleValue, offsetValue, embeddingDimension,
                  epsilon);
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> inputShared =
        AutodiffAccess::SharedNode(input);
    std::shared_ptr<GraphNode> scaleShared =
        AutodiffAccess::SharedNode(scale);
    std::shared_ptr<GraphNode> offsetShared =
        AutodiffAccess::SharedNode(offset);
    BackwardFunction backward =
        [inputShared, scaleShared, offsetShared, embeddingDimension,
         epsilon](const Tensor& gradient, GradientMap& gradients) -> Status {
        if (gradient.IsTyped<float>()) {
            return LayerNormBackwardTyped<float>(
                gradient, inputShared->Value(), scaleShared->Value(),
                embeddingDimension, epsilon, inputShared.get(),
                scaleShared.get(), offsetShared.get(), gradients);
        }
        if (gradient.IsTyped<double>()) {
            return LayerNormBackwardTyped<double>(
                gradient, inputShared->Value(), scaleShared->Value(),
                embeddingDimension, epsilon, inputShared.get(),
                scaleShared.get(), offsetShared.get(), gradients);
        }
        return Status::Failure(
            ErrorCode::NotSupported,
            "Layer normalization gradients require Float32 or Float64 tensors");
    };
    return MakeOperation(std::move(valueResult).Value(),
                         {inputShared, scaleShared, offsetShared},
                         std::move(backward));
}

Result<Variable> CausalSelfAttention(const Variable& query,
                                     const Variable& key,
                                     const Variable& value,
                                     std::size_t headCount) {
    GraphNode* queryNode = AutodiffAccess::Node(query);
    GraphNode* keyNode = AutodiffAccess::Node(key);
    GraphNode* valueNode = AutodiffAccess::Node(value);
    const Tensor& queryValue = queryNode->Value();
    const Tensor& keyValue = keyNode->Value();
    const Tensor& valueValue = valueNode->Value();
    if (!IsFloatingDataType(queryValue.Type()) ||
        !IsFloatingDataType(keyValue.Type()) ||
        !IsFloatingDataType(valueValue.Type())) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Causal self-attention requires Float32 or Float64 tensors"));
    }
    if (queryValue.Type() != keyValue.Type() ||
        queryValue.Type() != valueValue.Type()) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Causal self-attention inputs must share a data type"));
    }
    if (queryValue.Shape().Rank() != 3U ||
        !(keyValue.Shape() == queryValue.Shape()) ||
        !(valueValue.Shape() == queryValue.Shape())) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Causal self-attention inputs must share shape {batch, sequence, dimension}"));
    }
    const std::size_t batchSize = queryValue.Shape().Dimension(0);
    const std::size_t sequenceLength = queryValue.Shape().Dimension(1);
    const std::size_t embeddingDimension = queryValue.Shape().Dimension(2);
    if (batchSize == 0U || sequenceLength == 0U ||
        embeddingDimension == 0U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Causal self-attention dimensions must be greater than zero"));
    }
    if (headCount == 0U || embeddingDimension % headCount != 0U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Causal self-attention head count must divide the embedding dimension"));
    }

    Result<Tensor> valueResult = SelfAttention::Forward(
        queryValue, keyValue, valueValue, headCount);
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> queryShared =
        AutodiffAccess::SharedNode(query);
    std::shared_ptr<GraphNode> keyShared =
        AutodiffAccess::SharedNode(key);
    std::shared_ptr<GraphNode> valueShared =
        AutodiffAccess::SharedNode(value);
    BackwardFunction backward =
        [queryShared, keyShared, valueShared, batchSize, sequenceLength,
         embeddingDimension, headCount](
            const Tensor& gradient, GradientMap& gradients) -> Status {
        if (gradient.IsTyped<float>()) {
            return AttentionBackwardTyped<float>(
                gradient, queryShared->Value(), keyShared->Value(),
                valueShared->Value(), batchSize, sequenceLength,
                embeddingDimension, headCount, queryShared.get(),
                keyShared.get(), valueShared.get(), gradients);
        }
        if (gradient.IsTyped<double>()) {
            return AttentionBackwardTyped<double>(
                gradient, queryShared->Value(), keyShared->Value(),
                valueShared->Value(), batchSize, sequenceLength,
                embeddingDimension, headCount, queryShared.get(),
                keyShared.get(), valueShared.get(), gradients);
        }
        return Status::Failure(
            ErrorCode::NotSupported,
            "Causal self-attention gradients require Float32 or Float64 tensors");
    };
    return MakeOperation(std::move(valueResult).Value(),
                         {queryShared, keyShared, valueShared},
                         std::move(backward));
}

}  // namespace alaitake
