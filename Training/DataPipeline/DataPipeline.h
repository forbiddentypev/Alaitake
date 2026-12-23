#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Core/Status.h"
#include "Model/Tokenization/Encoding.h"
#include "Model/Tokenization/Tokenizer.h"
#include "Model/Tokenization/Vocabulary.h"
#include "Training/DataPipeline/TextDataset.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace alaitake {

struct SequenceBatch {
    Tensor inputs;
    Tensor targets;
};

struct DataPipelineConfig {
    std::size_t sequenceLength = 16;
    std::size_t stride = 0;  // Zero selects sequenceLength.
    std::size_t batchSize = 2;
    double validationFraction = 0.0;
    bool shuffleTraining = true;
    std::uint64_t shuffleSeed = 1;
    bool dropLastTrainingBatch = true;
    std::size_t maximumVocabularySize = 0;  // Zero disables the limit.
    EncodeOptions encodeOptions{};

    Status Validate() const;
};

// Converts a validated text dataset through an existing tokenizer into fixed
// length next-token prediction windows, deterministically partitions train and
// validation token streams, and serves reproducible shuffled batches.
class DataPipeline {
public:
    static Result<DataPipeline> Create(const TextDataset& dataset,
                                       const Tokenizer& tokenizer,
                                       const DataPipelineConfig& config);

    const DataPipelineConfig& Config() const noexcept;
    const DatasetProvenance& Provenance() const noexcept;
    std::size_t TotalTokenCount() const noexcept;
    std::size_t TrainingTokenCount() const noexcept;
    std::size_t ValidationTokenCount() const noexcept;
    std::size_t TrainingSampleCount() const noexcept;
    std::size_t ValidationSampleCount() const noexcept;
    std::size_t TrainingBatchCount() const noexcept;
    std::size_t ValidationBatchCount() const noexcept;
    TokenId MaximumTokenId() const noexcept;

    // Batch ordering is a deterministic function of shuffleSeed and epoch.
    Result<SequenceBatch> TrainingBatch(std::size_t epoch,
                                        std::size_t batchIndex) const;
    Result<SequenceBatch> TrainingBatchForStep(std::size_t globalStep) const;
    Result<SequenceBatch> ValidationBatch(std::size_t batchIndex) const;

private:
    DataPipeline(DataPipelineConfig config,
                 DatasetProvenance provenance,
                 std::vector<TokenId> trainingTokens,
                 std::vector<TokenId> validationTokens,
                 std::vector<std::size_t> trainingStarts,
                 std::vector<std::size_t> validationStarts,
                 std::size_t totalTokenCount,
                 std::size_t trainingBatchCount,
                 std::size_t validationBatchCount,
                 TokenId maximumTokenId);

    std::vector<std::size_t> TrainingOrder(std::size_t epoch) const;
    Result<SequenceBatch> MakeBatch(const std::vector<TokenId>& tokens,
                                    const std::vector<std::size_t>& starts,
                                    const std::vector<std::size_t>& order,
                                    std::size_t batchIndex,
                                    bool requireFullBatch) const;

    DataPipelineConfig mConfig;
    DatasetProvenance mProvenance;
    std::vector<TokenId> mTrainingTokens;
    std::vector<TokenId> mValidationTokens;
    std::vector<std::size_t> mTrainingStarts;
    std::vector<std::size_t> mValidationStarts;
    std::size_t mTotalTokenCount = 0;
    std::size_t mTrainingBatchCount = 0;
    std::size_t mValidationBatchCount = 0;
    TokenId mMaximumTokenId = 0;
};

}  // namespace alaitake
