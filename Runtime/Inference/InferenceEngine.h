#pragma once

#include "Core/Result.h"
#include "Model/AlaitakeModel.h"
#include "Model/Output/Logits.h"
#include "Model/Tokenization/Tokenizer.h"
#include "Runtime/Core/RuntimeTypes.h"
#include "Runtime/Memory/RuntimeMemory.h"
#include "Runtime/ModelLoader/RuntimeModelLoader.h"

#include <string>
#include <string_view>
#include <vector>

namespace alaitake {

// Loaded inference runtime session. Owns an independent model and tokenizer,
// enforces runtime limits, and executes generation through the model's
// incremental key/value cache. It does not depend on AlaitakeTraining.
class InferenceEngine {
public:
    static Result<InferenceEngine> Load(
        const std::string& checkpointPath,
        const std::string& tokenizerPath,
        const RuntimeLimits& limits = {});

    static Result<InferenceEngine> Create(LoadedModel loadedModel,
                                          Tokenizer tokenizer,
                                          const RuntimeLimits& limits = {});

    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;
    InferenceEngine(InferenceEngine&&) noexcept = default;
    InferenceEngine& operator=(InferenceEngine&&) noexcept = default;
    ~InferenceEngine() = default;

    const LoadedModelInfo& ModelInfo() const noexcept;
    const ModelConfig& Configuration() const noexcept;
    const Tokenizer& GetTokenizer() const noexcept;
    const RuntimeLimits& Limits() const noexcept;
    const RuntimeMemoryPlan& MemoryPlan() const noexcept;

    Result<std::vector<TokenId>> Encode(
        std::string_view text,
        const EncodeOptions& options = {}) const;
    Result<std::string> Decode(
        const std::vector<TokenId>& tokens,
        const DecodeOptions& options = {}) const;

    // Full-sequence forward pass with context and vocabulary validation.
    Result<Logits> Forward(const std::vector<TokenId>& tokens) const;

    Result<GenerationResult> Generate(
        std::string_view prompt,
        const GenerationOptions& options = {},
        const TokenCallback& tokenCallback = {}) const;

    Result<GenerationResult> GenerateTokens(
        const std::vector<TokenId>& promptTokens,
        const GenerationOptions& options = {},
        const TokenCallback& tokenCallback = {}) const;

private:
    InferenceEngine(AlaitakeModel model,
                    LoadedModelInfo info,
                    Tokenizer tokenizer,
                    RuntimeLimits limits,
                    RuntimeMemoryPlan memoryPlan);

    AlaitakeModel mModel;
    LoadedModelInfo mInfo;
    Tokenizer mTokenizer;
    RuntimeLimits mLimits;
    RuntimeMemoryPlan mMemoryPlan;
};

}  // namespace alaitake
