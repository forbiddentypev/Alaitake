#include "Training/DataPipeline/DataPipeline.h"

#include "Core/Numerical/TensorShape.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

constexpr std::uint64_t kSplitMixIncrement = 0x9E3779B97F4A7C15ULL;

class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed) : mState(seed) {}

    std::uint64_t Next() noexcept {
        mState += kSplitMixIncrement;
        std::uint64_t value = mState;
        value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
        return value ^ (value >> 31U);
    }

private:
    std::uint64_t mState;
};

std::vector<std::size_t> BuildWindowStarts(const std::vector<TokenId>& tokens,
                                           std::size_t sequenceLength,
                                           std::size_t stride) {
    std::vector<std::size_t> starts;
    if (tokens.size() <= sequenceLength) {
        return starts;
    }
    const std::size_t lastStart = tokens.size() - sequenceLength - 1U;
    std::size_t start = 0;
    while (start <= lastStart) {
        starts.push_back(start);
        if (stride > lastStart - start) {
            break;
        }
        start += stride;
    }
    return starts;
}

std::size_t CeilingDivide(std::size_t value, std::size_t divisor) noexcept {
    return value / divisor + (value % divisor == 0U ? 0U : 1U);
}

}  // namespace

Status DataPipelineConfig::Validate() const {
    if (sequenceLength == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Data pipeline sequenceLength must be greater than zero");
    }
    if (batchSize == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Data pipeline batchSize must be greater than zero");
    }
    if (!(validationFraction >= 0.0 && validationFraction < 1.0)) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Data pipeline validationFraction must be in [0, 1)");
    }
    return Status::Ok();
}

Result<DataPipeline> DataPipeline::Create(const TextDataset& dataset,
                                          const Tokenizer& tokenizer,
                                          const DataPipelineConfig& config) {
    const Status configStatus = config.Validate();
    if (!configStatus) {
        return Result<DataPipeline>::Failure(configStatus);
    }
    const std::size_t vocabularySize = tokenizer.GetVocabulary().Size();
    if (vocabularySize == 0U) {
        return Result<DataPipeline>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Data pipeline requires a non-empty tokenizer vocabulary"));
    }
    if (config.maximumVocabularySize != 0U &&
        vocabularySize > config.maximumVocabularySize) {
        return Result<DataPipeline>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Tokenizer vocabulary exceeds the configured model vocabulary size"));
    }
    if (config.maximumVocabularySize >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) +
            1U) {
        return Result<DataPipeline>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Configured model vocabulary exceeds Int32 token ID capacity"));
    }

    std::vector<TokenId> tokenStream;
    TokenId maximumTokenId = 0U;
    for (const std::string& document : dataset.Documents()) {
        Result<std::vector<TokenId>> encoded =
            tokenizer.Encode(document, config.encodeOptions);
        if (!encoded) {
            return Result<DataPipeline>::Failure(encoded.Error());
        }
        for (const TokenId tokenId : encoded.Value()) {
            if (config.maximumVocabularySize != 0U &&
                static_cast<std::uint64_t>(tokenId) >=
                    config.maximumVocabularySize) {
                return Result<DataPipeline>::Failure(Status::Failure(
                    ErrorCode::OutOfRange,
                    "Encoded token ID is outside the configured model vocabulary"));
            }
            if (tokenId >
                static_cast<TokenId>(
                    std::numeric_limits<std::int32_t>::max())) {
                return Result<DataPipeline>::Failure(Status::Failure(
                    ErrorCode::OutOfRange,
                    "Encoded token ID exceeds Int32 range"));
            }
            if (tokenId > maximumTokenId) {
                maximumTokenId = tokenId;
            }
            tokenStream.push_back(tokenId);
        }
    }
    if (tokenStream.empty()) {
        return Result<DataPipeline>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Dataset produced an empty token stream"));
    }

    const std::size_t sequenceLength = config.sequenceLength;
    if (tokenStream.size() <= sequenceLength) {
        return Result<DataPipeline>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token stream is too short to construct a next-token window"));
    }

    std::size_t validationTokenCount = 0;
    if (config.validationFraction > 0.0) {
        validationTokenCount = static_cast<std::size_t>(std::floor(
            static_cast<double>(tokenStream.size()) *
            config.validationFraction));
        const std::size_t minimumSegment = sequenceLength + 1U;
        if (validationTokenCount < minimumSegment) {
            validationTokenCount = minimumSegment;
        }
        if (validationTokenCount >= tokenStream.size() ||
            tokenStream.size() - validationTokenCount < minimumSegment) {
            return Result<DataPipeline>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Token stream is too short for the requested validation split"));
        }
    }
    const std::size_t trainingTokenCount =
        tokenStream.size() - validationTokenCount;

    std::vector<TokenId> trainingTokens(
        tokenStream.begin(),
        tokenStream.begin() +
            static_cast<std::ptrdiff_t>(trainingTokenCount));
    std::vector<TokenId> validationTokens(
        tokenStream.begin() +
            static_cast<std::ptrdiff_t>(trainingTokenCount),
        tokenStream.end());

    const std::size_t stride =
        config.stride == 0U ? sequenceLength : config.stride;
    std::vector<std::size_t> trainingStarts =
        BuildWindowStarts(trainingTokens, sequenceLength, stride);
    std::vector<std::size_t> validationStarts =
        BuildWindowStarts(validationTokens, sequenceLength, stride);
    if (trainingStarts.empty()) {
        return Result<DataPipeline>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Training split does not contain a complete sequence window"));
    }
    if (validationTokenCount > 0U && validationStarts.empty()) {
        return Result<DataPipeline>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Validation split does not contain a complete sequence window"));
    }

    const std::size_t trainingBatchCount =
        config.dropLastTrainingBatch
            ? trainingStarts.size() / config.batchSize
            : CeilingDivide(trainingStarts.size(), config.batchSize);
    if (trainingBatchCount == 0U) {
        return Result<DataPipeline>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Training split does not contain a full batch"));
    }
    const std::size_t validationBatchCount =
        validationStarts.empty()
            ? 0U
            : CeilingDivide(validationStarts.size(), config.batchSize);

    const std::size_t totalTokenCount = tokenStream.size();
    return Result<DataPipeline>::Success(DataPipeline(
        config, dataset.Provenance(), std::move(trainingTokens),
        std::move(validationTokens), std::move(trainingStarts),
        std::move(validationStarts), totalTokenCount, trainingBatchCount,
        validationBatchCount, maximumTokenId));
}

DataPipeline::DataPipeline(DataPipelineConfig config,
                           DatasetProvenance provenance,
                           std::vector<TokenId> trainingTokens,
                           std::vector<TokenId> validationTokens,
                           std::vector<std::size_t> trainingStarts,
                           std::vector<std::size_t> validationStarts,
                           std::size_t totalTokenCount,
                           std::size_t trainingBatchCount,
                           std::size_t validationBatchCount,
                           TokenId maximumTokenId)
    : mConfig(config),
      mProvenance(std::move(provenance)),
      mTrainingTokens(std::move(trainingTokens)),
      mValidationTokens(std::move(validationTokens)),
      mTrainingStarts(std::move(trainingStarts)),
      mValidationStarts(std::move(validationStarts)),
      mTotalTokenCount(totalTokenCount),
      mTrainingBatchCount(trainingBatchCount),
      mValidationBatchCount(validationBatchCount),
      mMaximumTokenId(maximumTokenId) {}

const DataPipelineConfig& DataPipeline::Config() const noexcept {
    return mConfig;
}

const DatasetProvenance& DataPipeline::Provenance() const noexcept {
    return mProvenance;
}

std::size_t DataPipeline::TotalTokenCount() const noexcept {
    return mTotalTokenCount;
}

std::size_t DataPipeline::TrainingTokenCount() const noexcept {
    return mTrainingTokens.size();
}

std::size_t DataPipeline::ValidationTokenCount() const noexcept {
    return mValidationTokens.size();
}

std::size_t DataPipeline::TrainingSampleCount() const noexcept {
    return mTrainingStarts.size();
}

std::size_t DataPipeline::ValidationSampleCount() const noexcept {
    return mValidationStarts.size();
}

std::size_t DataPipeline::TrainingBatchCount() const noexcept {
    return mTrainingBatchCount;
}

std::size_t DataPipeline::ValidationBatchCount() const noexcept {
    return mValidationBatchCount;
}

TokenId DataPipeline::MaximumTokenId() const noexcept {
    return mMaximumTokenId;
}

std::vector<std::size_t> DataPipeline::TrainingOrder(
    std::size_t epoch) const {
    std::vector<std::size_t> order(mTrainingStarts.size());
    for (std::size_t index = 0; index < order.size(); ++index) {
        order[index] = index;
    }
    if (!mConfig.shuffleTraining || order.size() < 2U) {
        return order;
    }
    const std::uint64_t epochSeed =
        mConfig.shuffleSeed +
        static_cast<std::uint64_t>(epoch + 1U) * kSplitMixIncrement;
    SplitMix64 generator(epochSeed);
    for (std::size_t index = order.size() - 1U; index > 0U; --index) {
        const std::size_t swapIndex =
            static_cast<std::size_t>(generator.Next() % (index + 1U));
        std::swap(order[index], order[swapIndex]);
    }
    return order;
}

Result<SequenceBatch> DataPipeline::MakeBatch(
    const std::vector<TokenId>& tokens,
    const std::vector<std::size_t>& starts,
    const std::vector<std::size_t>& order,
    std::size_t batchIndex,
    bool requireFullBatch) const {
    if (order.size() != starts.size()) {
        return Result<SequenceBatch>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Batch sample order does not match the sequence window count"));
    }
    const std::size_t batchCount =
        requireFullBatch
            ? order.size() / mConfig.batchSize
            : CeilingDivide(order.size(), mConfig.batchSize);
    if (batchIndex >= batchCount) {
        return Result<SequenceBatch>::Failure(Status::Failure(
            ErrorCode::OutOfRange,
            "Batch index is outside the data pipeline epoch"));
    }
    const std::size_t startSample = batchIndex * mConfig.batchSize;
    const std::size_t remaining = order.size() - startSample;
    const std::size_t sampleCount =
        std::min(mConfig.batchSize, remaining);
    if (requireFullBatch && sampleCount != mConfig.batchSize) {
        return Result<SequenceBatch>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Drop-last batch contains fewer samples than batchSize"));
    }

    const std::size_t sequenceLength = mConfig.sequenceLength;
    const std::size_t shapeDimensions[] = {sampleCount, sequenceLength};
    Result<TensorShape> shapeResult =
        TensorShape::Create(std::initializer_list<std::size_t>{
            shapeDimensions[0], shapeDimensions[1]});
    if (!shapeResult) {
        return Result<SequenceBatch>::Failure(shapeResult.Error());
    }
    Result<Tensor> inputResult =
        Tensor::Zeros(DataType::Int32, shapeResult.Value());
    if (!inputResult) {
        return Result<SequenceBatch>::Failure(inputResult.Error());
    }
    Result<Tensor> targetResult =
        Tensor::Zeros(DataType::Int32, shapeResult.Value());
    if (!targetResult) {
        return Result<SequenceBatch>::Failure(targetResult.Error());
    }

    Tensor inputs = std::move(inputResult).Value();
    Tensor targets = std::move(targetResult).Value();
    std::int32_t* inputData = inputs.Data<std::int32_t>();
    std::int32_t* targetData = targets.Data<std::int32_t>();
    for (std::size_t sample = 0; sample < sampleCount; ++sample) {
        const std::size_t windowIndex = order[startSample + sample];
        const std::size_t windowStart = starts[windowIndex];
        for (std::size_t position = 0; position < sequenceLength;
             ++position) {
            const std::size_t outputIndex =
                sample * sequenceLength + position;
            inputData[outputIndex] = static_cast<std::int32_t>(
                tokens[windowStart + position]);
            targetData[outputIndex] = static_cast<std::int32_t>(
                tokens[windowStart + position + 1U]);
        }
    }
    return Result<SequenceBatch>::Success(
        SequenceBatch{std::move(inputs), std::move(targets)});
}

Result<SequenceBatch> DataPipeline::TrainingBatch(
    std::size_t epoch, std::size_t batchIndex) const {
    if (batchIndex >= mTrainingBatchCount) {
        return Result<SequenceBatch>::Failure(Status::Failure(
            ErrorCode::OutOfRange,
            "Training batch index is outside the epoch"));
    }
    const std::vector<std::size_t> order = TrainingOrder(epoch);
    return MakeBatch(mTrainingTokens, mTrainingStarts, order, batchIndex,
                     mConfig.dropLastTrainingBatch);
}

Result<SequenceBatch> DataPipeline::TrainingBatchForStep(
    std::size_t globalStep) const {
    if (mTrainingBatchCount == 0U) {
        return Result<SequenceBatch>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Data pipeline has no training batches"));
    }
    const std::size_t epoch = globalStep / mTrainingBatchCount;
    const std::size_t batchIndex = globalStep % mTrainingBatchCount;
    return TrainingBatch(epoch, batchIndex);
}

Result<SequenceBatch> DataPipeline::ValidationBatch(
    std::size_t batchIndex) const {
    if (batchIndex >= mValidationBatchCount) {
        return Result<SequenceBatch>::Failure(Status::Failure(
            ErrorCode::OutOfRange,
            "Validation batch index is outside the available batches"));
    }
    std::vector<std::size_t> order(mValidationStarts.size());
    for (std::size_t index = 0; index < order.size(); ++index) {
        order[index] = index;
    }
    return MakeBatch(mValidationTokens, mValidationStarts, order, batchIndex,
                     false);
}

}  // namespace alaitake
