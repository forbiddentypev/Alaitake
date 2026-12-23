#pragma once

#include "Model/AlaitakeModel.h"
#include "Training/InstructionTuning/InstructionDataset.h"
#include "Training/Optimization/AdamW.h"
#include "Training/Pretraining/Trainer.h"

#include <cstdint>

namespace alaitake {

struct InstructionEvaluation {
    double loss = 0.0;
    double tokenAccuracy = 0.0;
    std::size_t targetTokens = 0;
};

struct InstructionTrainingResult {
    AdamWState optimizerState;
    std::size_t steps = 0;
    double finalBatchLoss = 0.0;
};

Result<InstructionEvaluation> EvaluateInstructions(
    const AlaitakeModel& model, const InstructionDataset& dataset,
    std::size_t batchSize);

// Starts a new optimizer from the supplied model parameters. The caller owns
// the model and can save the returned optimizer state with a checkpoint.
Result<InstructionTrainingResult> TrainInstructions(
    AlaitakeModel& model, const InstructionDataset& dataset,
    const TrainingConfig& config, std::size_t batchSize, std::uint64_t shuffleSeed,
    const TrainingObserver& observer = {});

}  // namespace alaitake
