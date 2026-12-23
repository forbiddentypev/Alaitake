#pragma once

#include "Core/Result.h"
#include "Model/AlaitakeModel.h"
#include "Training/DataPipeline/DataPipeline.h"

#include <cstddef>

namespace alaitake {

// Evaluation of autoregressive next-token prediction over all validation
// batches in a data pipeline without modifying model parameters.
struct NextTokenEvaluation {
    double loss = 0.0;
    double accuracy = 0.0;
    std::size_t tokenCount = 0;
    std::size_t batchCount = 0;
};

Result<NextTokenEvaluation> EvaluateNextTokenPrediction(
    const AlaitakeModel& model,
    const DataPipeline& data);

}  // namespace alaitake
