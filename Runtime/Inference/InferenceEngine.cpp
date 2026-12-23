#include "Runtime/Inference/InferenceEngine.h"

#include "Core/Numerical/TensorShape.h"
#include "Runtime/Generation/TextGenerator.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

Result<Tensor> BuildTokenTensor(const std::vector<TokenId>& tokens) {
    if (tokens.empty()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token sequence must not be empty"));
    }
    const std::size_t dimensions[] = {1U, tokens.size()};
    Result<TensorShape> shapeResult = TensorShape::Create(dimensions);
    if (!shapeResult) {
        return Result<Tensor>::Failure(shapeResult.Error());
    }
    Result<Tensor> tensorResult =
        Tensor::Zeros(DataType::Int32, shapeResult.Value());
    if (!tensorResult) {
        return Result<Tensor>::Failure(tensorResult.Error());
    }
    Tensor tensor = std::move(tensorResult).Value();
    std::int32_t* data = tensor.Data<std::int32_t>();
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        if (tokens[index] >
            static_cast<TokenId>(std::numeric_limits<std::int32_t>::max())) {
            return Result<Tensor>::Failure(Status::Failure(
                ErrorCode::OutOfRange,
                "Token ID exceeds the model input range"));
        }
        data[index] = static_cast<std::int32_t>(tokens[index]);
    }
    return Result<Tensor>::Success(std::move(tensor));
}

}  // namespace

Result<InferenceEngine> InferenceEngine::Load(
    const std::string& checkpointPath,
    const std::string& tokenizerPath,
    const RuntimeLimits& limits) {
    const Status limitsStatus = ValidateRuntimeLimits(limits);
    if (!limitsStatus) {
        return Result<InferenceEngine>::Failure(limitsStatus);
    }
    Result<LoadedModel> loaded =
        RuntimeModelLoader::LoadCheckpoint(checkpointPath, limits);
    if (!loaded) {
        return Result<InferenceEngine>::Failure(loaded.Error());
    }
    Result<Tokenizer> tokenizer = RuntimeModelLoader::LoadTokenizer(
        tokenizerPath, loaded.Value().info.configuration);
    if (!tokenizer) {
        return Result<InferenceEngine>::Failure(tokenizer.Error());
    }
    return Create(std::move(loaded).Value(), std::move(tokenizer).Value(),
                  limits);
}

Result<InferenceEngine> InferenceEngine::Create(
    LoadedModel loadedModel,
    Tokenizer tokenizer,
    const RuntimeLimits& limits) {
    const Status limitsStatus = ValidateRuntimeLimits(limits);
    if (!limitsStatus) {
        return Result<InferenceEngine>::Failure(limitsStatus);
    }
    const ModelConfig& config =
        loadedModel.model.Configuration();
    if (tokenizer.GetVocabulary().Size() != config.vocabularySize) {
        return Result<InferenceEngine>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Tokenizer vocabulary size does not match the model configuration"));
    }
    Result<RuntimeMemoryPlan> planResult =
        PlanInferenceMemory(config, limits);
    if (!planResult) {
        return Result<InferenceEngine>::Failure(planResult.Error());
    }
    AlaitakeModel model = std::move(loadedModel.model);
    LoadedModelInfo info = loadedModel.info;
    return Result<InferenceEngine>::Success(InferenceEngine(
        std::move(model), std::move(info), std::move(tokenizer), limits,
        planResult.Value()));
}

InferenceEngine::InferenceEngine(AlaitakeModel model,
                                 LoadedModelInfo info,
                                 Tokenizer tokenizer,
                                 RuntimeLimits limits,
                                 RuntimeMemoryPlan memoryPlan)
    : mModel(std::move(model)),
      mInfo(std::move(info)),
      mTokenizer(std::move(tokenizer)),
      mLimits(limits),
      mMemoryPlan(memoryPlan) {}

const LoadedModelInfo& InferenceEngine::ModelInfo() const noexcept {
    return mInfo;
}

const ModelConfig& InferenceEngine::Configuration() const noexcept {
    return mModel.Configuration();
}

const Tokenizer& InferenceEngine::GetTokenizer() const noexcept {
    return mTokenizer;
}

const RuntimeLimits& InferenceEngine::Limits() const noexcept {
    return mLimits;
}

const RuntimeMemoryPlan& InferenceEngine::MemoryPlan() const noexcept {
    return mMemoryPlan;
}

Result<std::vector<TokenId>> InferenceEngine::Encode(
    std::string_view text,
    const EncodeOptions& options) const {
    if (text.empty()) {
        return Result<std::vector<TokenId>>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Text to encode must not be empty"));
    }
    return mTokenizer.Encode(text, options);
}

Result<std::string> InferenceEngine::Decode(
    const std::vector<TokenId>& tokens,
    const DecodeOptions& options) const {
    return mTokenizer.Decode(tokens, options);
}

Result<Logits> InferenceEngine::Forward(
    const std::vector<TokenId>& tokens) const {
    if (tokens.empty()) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token sequence must not be empty"));
    }
    if (tokens.size() > mModel.Configuration().contextLength) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token sequence exceeds the model context length"));
    }
    for (const TokenId token : tokens) {
        if (static_cast<std::size_t>(token) >=
            mModel.Configuration().vocabularySize) {
            return Result<Logits>::Failure(Status::Failure(
                ErrorCode::OutOfRange,
                "Token ID is outside the model vocabulary"));
        }
    }
    Result<Tensor> tensor = BuildTokenTensor(tokens);
    if (!tensor) {
        return Result<Logits>::Failure(tensor.Error());
    }
    return mModel.Forward(tensor.Value());
}

Result<GenerationResult> InferenceEngine::Generate(
    std::string_view prompt,
    const GenerationOptions& options,
    const TokenCallback& tokenCallback) const {
    Result<std::vector<TokenId>> encoded = mTokenizer.Encode(prompt);
    if (!encoded) {
        return Result<GenerationResult>::Failure(encoded.Error());
    }
    if (encoded.Value().empty()) {
        return Result<GenerationResult>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Prompt produced no tokens"));
    }
    return GenerateTokens(encoded.Value(), options, tokenCallback);
}

Result<GenerationResult> InferenceEngine::GenerateTokens(
    const std::vector<TokenId>& promptTokens,
    const GenerationOptions& options,
    const TokenCallback& tokenCallback) const {
    return GenerateText(mModel, mTokenizer, mLimits, promptTokens, options,
                        tokenCallback);
}

}  // namespace alaitake
