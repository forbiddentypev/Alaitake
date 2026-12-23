#include "Model/Transformer/Attention/SelfAttention.h"

#include <cmath>
#include <cstddef>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

template <typename T>
Result<Tensor> CausalAttention(const Tensor& query,
                               const Tensor& key,
                               const Tensor& value,
                               std::size_t batchSize,
                               std::size_t sequenceLength,
                               std::size_t embeddingDimension,
                               std::size_t headCount) {
    Result<Tensor> outputResult =
        Tensor::Zeros(query.Type(), query.Shape());
    if (!outputResult) {
        return Result<Tensor>::Failure(outputResult.Error());
    }

    Tensor output = std::move(outputResult).Value();
    const T* queryData = query.Data<T>();
    const T* keyData = key.Data<T>();
    const T* valueData = value.Data<T>();
    T* outputData = output.Data<T>();

    const std::size_t headDimension = embeddingDimension / headCount;
    const double scale =
        1.0 / std::sqrt(static_cast<double>(headDimension));
    std::vector<double> weights;
    try {
        weights.assign(sequenceLength, 0.0);
    } catch (const std::bad_alloc&) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Attention score buffer allocation failed"));
    } catch (const std::length_error&) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Attention score buffer exceeds maximum size"));
    }

    for (std::size_t batch = 0; batch < batchSize; ++batch) {
        for (std::size_t head = 0; head < headCount; ++head) {
            const std::size_t headOffset = head * headDimension;
            for (std::size_t queryIndex = 0;
                 queryIndex < sequenceLength;
                 ++queryIndex) {
                const std::size_t queryOffset =
                    (batch * sequenceLength + queryIndex) *
                        embeddingDimension +
                    headOffset;

                double maximumScore = 0.0;
                for (std::size_t keyIndex = 0;
                     keyIndex <= queryIndex;
                     ++keyIndex) {
                    const std::size_t keyOffset =
                        (batch * sequenceLength + keyIndex) *
                            embeddingDimension +
                        headOffset;
                    double dotProduct = 0.0;
                    for (std::size_t dimension = 0;
                         dimension < headDimension;
                         ++dimension) {
                        dotProduct +=
                            static_cast<double>(queryData[queryOffset +
                                                           dimension]) *
                            static_cast<double>(
                                keyData[keyOffset + dimension]);
                    }
                    const double score = dotProduct * scale;
                    weights[keyIndex] = score;
                    if (keyIndex == 0U || score > maximumScore) {
                        maximumScore = score;
                    }
                }

                double weightSum = 0.0;
                for (std::size_t keyIndex = 0;
                     keyIndex <= queryIndex;
                     ++keyIndex) {
                    const double weight =
                        std::exp(weights[keyIndex] - maximumScore);
                    weights[keyIndex] = weight;
                    weightSum += weight;
                }

                const std::size_t outputOffset = queryOffset;
                for (std::size_t dimension = 0;
                     dimension < headDimension;
                     ++dimension) {
                    double weightedValue = 0.0;
                    for (std::size_t keyIndex = 0;
                         keyIndex <= queryIndex;
                         ++keyIndex) {
                        const std::size_t valueOffset =
                            (batch * sequenceLength + keyIndex) *
                                embeddingDimension +
                            headOffset;
                        weightedValue +=
                            weights[keyIndex] *
                            static_cast<double>(
                                valueData[valueOffset + dimension]);
                    }
                    outputData[outputOffset + dimension] =
                        static_cast<T>(weightedValue / weightSum);
                }
            }
        }
    }

    return Result<Tensor>::Success(std::move(output));
}

}  // namespace

Result<Tensor> SelfAttention::Forward(const Tensor& query,
                                      const Tensor& key,
                                      const Tensor& value,
                                      std::size_t headCount) {
    if (!IsFloatingDataType(query.Type()) ||
        !IsFloatingDataType(key.Type()) ||
        !IsFloatingDataType(value.Type())) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Self-attention requires Float32 or Float64 tensors"));
    }
    if (query.Type() != key.Type() || query.Type() != value.Type()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Self-attention query, key, and value types must match"));
    }
    if (query.Shape().Rank() != 3U || key.Shape() != query.Shape() ||
        value.Shape() != query.Shape()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Self-attention inputs must share shape {batch, sequence, dimension}"));
    }

    const std::size_t batchSize = query.Shape().Dimension(0);
    const std::size_t sequenceLength = query.Shape().Dimension(1);
    const std::size_t embeddingDimension = query.Shape().Dimension(2);
    if (batchSize == 0U || sequenceLength == 0U ||
        embeddingDimension == 0U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Self-attention dimensions must be greater than zero"));
    }
    if (headCount == 0U ||
        embeddingDimension % headCount != 0U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Self-attention head count must divide the embedding dimension"));
    }

    if (query.Type() == DataType::Float32) {
        return CausalAttention<float>(
            query, key, value, batchSize, sequenceLength,
            embeddingDimension, headCount);
    }
    return CausalAttention<double>(
        query, key, value, batchSize, sequenceLength,
        embeddingDimension, headCount);
}

}  // namespace alaitake
