#include "Model/Embeddings/TokenEmbeddings.h"

#include "Core/Numerical/TensorShape.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

template <typename ValueT, typename IdT>
Result<Tensor> LookupTokens(const Tensor& table,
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
    const IdT* idData = tokenIds.Data<IdT>();
    ValueT* outputData = output.Data<ValueT>();
    const std::size_t tokenCount = batchSize * sequenceLength;

    for (std::size_t index = 0; index < tokenCount; ++index) {
        const IdT id = idData[index];
        if (id < static_cast<IdT>(0) ||
            static_cast<std::uint64_t>(id) >=
                static_cast<std::uint64_t>(vocabularySize)) {
            return Result<Tensor>::Failure(Status::Failure(
                ErrorCode::OutOfRange,
                "Token ID is outside the embedding vocabulary range"));
        }
        const std::size_t row = static_cast<std::size_t>(id);
        const ValueT* source = tableData + row * embeddingDimension;
        ValueT* destination = outputData + index * embeddingDimension;
        for (std::size_t dimension = 0; dimension < embeddingDimension;
             ++dimension) {
            destination[dimension] = source[dimension];
        }
    }
    return Result<Tensor>::Success(std::move(output));
}

}  // namespace

Result<TokenEmbeddings> TokenEmbeddings::Create(
    std::size_t vocabularySize,
    std::size_t embeddingDimension,
    DataType dataType,
    double standardDeviation,
    ParameterInitializer& initializer) {
    if (vocabularySize == 0U) {
        return Result<TokenEmbeddings>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token embedding vocabulary size must be greater than zero"));
    }
    if (embeddingDimension == 0U) {
        return Result<TokenEmbeddings>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token embedding dimension must be greater than zero"));
    }

    Result<TensorShape> shapeResult =
        TensorShape::Create(std::initializer_list<std::size_t>{
            vocabularySize, embeddingDimension});
    if (!shapeResult) {
        return Result<TokenEmbeddings>::Failure(shapeResult.Error());
    }
    Result<Weight> tableResult = initializer.CreateNormalWeight(
        shapeResult.Value(), standardDeviation, dataType);
    if (!tableResult) {
        return Result<TokenEmbeddings>::Failure(tableResult.Error());
    }
    return Result<TokenEmbeddings>::Success(TokenEmbeddings(
        vocabularySize, embeddingDimension, std::move(tableResult).Value()));
}

Result<Tensor> TokenEmbeddings::Forward(const Tensor& tokenIds) const {
    if (!tokenIds.IsTyped<std::int32_t>() &&
        !tokenIds.IsTyped<std::int64_t>()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Token IDs must be an Int32 or Int64 tensor"));
    }
    if (tokenIds.Shape().Rank() != 2U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token IDs must have shape {batch, sequence}"));
    }
    const std::size_t batchSize = tokenIds.Shape().Dimension(0);
    const std::size_t sequenceLength = tokenIds.Shape().Dimension(1);
    if (batchSize == 0U || sequenceLength == 0U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token ID batches and sequences must not be empty"));
    }

    if (mTable.Type() == DataType::Float32) {
        if (tokenIds.IsTyped<std::int32_t>()) {
            return LookupTokens<float, std::int32_t>(
                mTable.Values(), tokenIds, mVocabularySize,
                mEmbeddingDimension, batchSize, sequenceLength);
        }
        return LookupTokens<float, std::int64_t>(
            mTable.Values(), tokenIds, mVocabularySize, mEmbeddingDimension,
            batchSize, sequenceLength);
    }
    if (tokenIds.IsTyped<std::int32_t>()) {
        return LookupTokens<double, std::int32_t>(
            mTable.Values(), tokenIds, mVocabularySize, mEmbeddingDimension,
            batchSize, sequenceLength);
    }
    return LookupTokens<double, std::int64_t>(
        mTable.Values(), tokenIds, mVocabularySize, mEmbeddingDimension,
        batchSize, sequenceLength);
}

std::size_t TokenEmbeddings::VocabularySize() const noexcept {
    return mVocabularySize;
}

std::size_t TokenEmbeddings::EmbeddingDimension() const noexcept {
    return mEmbeddingDimension;
}

DataType TokenEmbeddings::Type() const noexcept {
    return mTable.Type();
}

std::size_t TokenEmbeddings::ParameterCount() const noexcept {
    return mTable.ParameterCount();
}

std::vector<const Tensor*> TokenEmbeddings::ParameterTensors() const {
    return {&mTable.Values()};
}

std::vector<Tensor*> TokenEmbeddings::MutableParameterTensors() {
    return {&mTable.MutableValues()};
}

TokenEmbeddings::TokenEmbeddings(std::size_t vocabularySize,
                                 std::size_t embeddingDimension,
                                 Weight table)
    : mVocabularySize(vocabularySize),
      mEmbeddingDimension(embeddingDimension),
      mTable(std::move(table)) {}

}  // namespace alaitake
