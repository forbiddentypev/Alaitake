#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Model/ModelConfig.h"
#include "Training/Optimization/AdamW.h"

#include <cstddef>
#include <string>
#include <vector>

namespace alaitake {

// Versioned checkpoint containing the model definition, actual model
// parameters, AdamW optimizer state, and completed optimizer step count.
struct Checkpoint {
    ModelConfig modelConfig;
    std::vector<Tensor> parameters;
    AdamWState optimizerState;
    std::size_t globalStep = 0;

    // Saves atomically through a temporary file in the checkpoint directory.
    Status Save(const std::string& path) const;
    static Result<Checkpoint> Load(const std::string& path);
};

}  // namespace alaitake
