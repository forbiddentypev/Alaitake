#pragma once

#include "Core/Result.h"
#include "Model/AlaitakeModel.h"
#include "Model/Tokenization/Tokenizer.h"
#include "Runtime/Core/RuntimeTypes.h"

#include <vector>

namespace alaitake {

// Autoregressive token generation over a loaded model using the model's
// incremental key/value cache. Prompt tokens must already be encoded.
Result<GenerationResult> GenerateText(
    const AlaitakeModel& model,
    const Tokenizer& tokenizer,
    const RuntimeLimits& limits,
    const std::vector<TokenId>& promptTokens,
    const GenerationOptions& options,
    const TokenCallback& tokenCallback = {});

}  // namespace alaitake
