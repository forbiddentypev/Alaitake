#include "Model/Embeddings/PositionalEmbeddings.h"

#include "Core/Numerical/TensorShape.h"

#include <cstddef>
#include <initializer_list>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

template <typename T>
Result<Tensor> AddPositions(const Tensor& tokenEmbeddings,
                            const Tensor& positionTable,
                            std::size_t batchSize,
                            std::size_t sequenceLength,
                            std::size_t embeddingDimension,
                            std::size_t positionOffset) {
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
            const std::size_t absolutePosition = positionOffset + position;
            const std::size_t positionOffsetInTable =
                absolutePosition * embeddingDimension;
            for (std::size_t dimension = 0; dimension < embeddingDimension;
                 ++dimension) {
                outputData[tokenOffset + dimension] =
                    inputData[tokenOffset + dimension] +
                    positionData[positionOffsetInTable + dimension];
            }
        }
    }
    return Result<Tensor>::Success(std::move(output));
}

}  // namespace

Result<PositionalEmbeddings> PositionalEmbeddings::Create(
    std::size_t contextLength,
    std::size_t embeddingDimension,
    DataType dataType,
    double standardDeviation,
    ParameterInitializer& initializer) {
    if (contextLength == 0U) {
        return Result<PositionalEmbeddings>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Positional embedding context length must be greater than zero"));
    }
    if (embeddingDimension == 0U) {
        return Result<PositionalEmbeddings>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Positional embedding dimension must be greater than zero"));
    }

    Result<TensorShape> shapeResult =
        TensorShape::Create(std::initializer_list<std::size_t>{
            contextLength, embeddingDimension});
    if (!shapeResult) {
        return Result<PositionalEmbeddings>::Failure(shapeResult.Error());
    }
    Result<Weight> tableResult = initializer.CreateNormalWeight(
        shapeResult.Value(), standardDeviation, dataType);
    if (!tableResult) {
        return Result<PositionalEmbeddings>::Failure(tableResult.Error());
    }
    return Result<PositionalEmbeddings>::Success(PositionalEmbeddings(
        contextLength, embeddingDimension, std::move(tableResult).Value()));
}

Result<Tensor> PositionalEmbeddings::Apply(
    const Tensor& tokenEmbeddings) const {
    return Apply(tokenEmbeddings, 0U);
}

Result<Tensor> PositionalEmbeddings::Apply(
    const Tensor& tokenEmbeddings,
    std::size_t positionOffset) const {
    if (!IsFloatingDataType(tokenEmbeddings.Type())) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Positional embeddings require a Float32 or Float64 tensor"));
    }
    if (tokenEmbeddings.Type() != mTable.Type()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token embeddings and positional embeddings data types do not match"));
    }
    if (tokenEmbeddings.Shape().Rank() != 3U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token embeddings must have shape {batch, sequence, dimension}"));
    }

    const std::size_t batchSize = tokenEmbeddings.Shape().Dimension(0);
    const std::size_t sequenceLength = tokenEmbeddings.Shape().Dimension(1);
    const std::size_t embeddingDimension =
        tokenEmbeddings.Shape().Dimension(2);
    if (batchSize == 0U || sequenceLength == 0U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token embedding batches and sequences must not be empty"));
    }
    if (embeddingDimension != mEmbeddingDimension) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token embedding dimension does not match the positional table"));
    }
    if (sequenceLength > mContextLength ||
        positionOffset > mContextLength - sequenceLength) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Sequence length exceeds the configured context length"));
    }

    if (mTable.Type() == DataType::Float32) {
        return AddPositions<float>(tokenEmbeddings, mTable.Values(), batchSize,
                                   sequenceLength, embeddingDimension,
                                   positionOffset);
    }
    return AddPositions<double>(tokenEmbeddings, mTable.Values(), batchSize,
                                sequenceLength, embeddingDimension,
                                positionOffset);
}

std::size_t PositionalEmbeddings::ContextLength() const noexcept {
    return mContextLength;
}

std::size_t PositionalEmbeddings::EmbeddingDimension() const noexcept {
    return mEmbeddingDimension;
}

DataType PositionalEmbeddings::Type() const noexcept {
    return mTable.Type();
}

std::size_t PositionalEmbeddings::ParameterCount() const noexcept {
    return mTable.ParameterCount();
}

std::vector<const Tensor*> PositionalEmbeddings::ParameterTensors() const {
    return {&mTable.Values()};
}

std::vector<Tensor*> PositionalEmbeddings::MutableParameterTensors() {
    return {&mTable.MutableValues()};
}

PositionalEmbeddings::PositionalEmbeddings(std::size_t contextLength,
                                           std::size_t embeddingDimension,
                                           Weight table)
    : mContextLength(contextLength),
      mEmbeddingDimension(embeddingDimension),
      mTable(std::move(table)) {}

}  // namespace alaitake
