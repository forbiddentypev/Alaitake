#pragma once

#include "Core/Result.h"
#include "Model/AlaitakeModel.h"
#include "Model/Tokenization/Tokenizer.h"
#include "Runtime/Core/RuntimeTypes.h"

#include <string>

namespace alaitake {

// Independently loaded model and its validated metadata.
struct LoadedModel {
    AlaitakeModel model;
    LoadedModelInfo info;
};

// Loads trained checkpoints and tokenizers without depending on the training
// subsystem. Checkpoint payloads are checksum-verified and range-checked before
// parameters are moved into a fresh inference model.
class RuntimeModelLoader {
public:
    static Result<LoadedModel> LoadCheckpoint(
        const std::string& checkpointPath,
        const RuntimeLimits& limits = {});

    static Result<Tokenizer> LoadTokenizer(
        const std::string& tokenizerPath,
        const ModelConfig& modelConfig);
};

}  // namespace alaitake
