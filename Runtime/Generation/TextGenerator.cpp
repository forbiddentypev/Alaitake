#include "Runtime/Generation/TextGenerator.h"

#include "Core/Numerical/TensorShape.h"
#include "Model/Inference/KeyValueCache.h"
#include "Runtime/Generation/TokenSampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

Result<Tensor> MakeTokenTensor(const std::vector<TokenId>& tokens) {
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
        const TokenId token = tokens[index];
        if (token >
            static_cast<TokenId>(std::numeric_limits<std::int32_t>::max())) {
            return Result<Tensor>::Failure(Status::Failure(
                ErrorCode::OutOfRange,
                "Token ID exceeds the model input range"));
        }
        data[index] = static_cast<std::int32_t>(token);
    }
    return Result<Tensor>::Success(std::move(tensor));
}

bool ContainsToken(const std::vector<TokenId>& tokens, TokenId token) {
    return std::find(tokens.begin(), tokens.end(), token) != tokens.end();
}

}  // namespace

Result<GenerationResult> GenerateText(
    const AlaitakeModel& model,
    const Tokenizer& tokenizer,
    const RuntimeLimits& limits,
    const std::vector<TokenId>& promptTokens,
    const GenerationOptions& options,
    const TokenCallback& tokenCallback) {
    const ModelConfig& config = model.Configuration();
    const Vocabulary& vocabulary = tokenizer.GetVocabulary();
    if (vocabulary.Size() != config.vocabularySize) {
        return Result<GenerationResult>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Tokenizer vocabulary size does not match the model configuration"));
    }
    const Status optionsStatus = ValidateGenerationOptions(
        options, limits, vocabulary.Size());
    if (!optionsStatus) {
        return Result<GenerationResult>::Failure(optionsStatus);
    }
    if (promptTokens.empty()) {
        return Result<GenerationResult>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Prompt produced no tokens"));
    }
    for (const TokenId token : promptTokens) {
        if (static_cast<std::size_t>(token) >= vocabulary.Size()) {
            return Result<GenerationResult>::Failure(Status::Failure(
                ErrorCode::OutOfRange,
                "Prompt token ID is outside the model vocabulary"));
        }
    }

    const std::size_t contextLength = config.contextLength;
    std::vector<TokenId> effectivePrompt = promptTokens;
    if (effectivePrompt.size() > contextLength) {
        if (options.contextOverflow == ContextOverflowPolicy::Reject) {
            return Result<GenerationResult>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Prompt length exceeds the model context length"));
        }
        const std::size_t reserve = std::min(
            options.maxNewTokens,
            contextLength > 0U ? contextLength - 1U : 0U);
        const std::size_t keep = contextLength - reserve;
        const std::size_t start = effectivePrompt.size() - keep;
        effectivePrompt.assign(
            effectivePrompt.begin() + static_cast<std::ptrdiff_t>(start),
            effectivePrompt.end());
    }

    // Allocate only the positions this request can use. The subtraction
    // avoids overflow when a caller supplies a large generation bound.
    const std::size_t available = contextLength - effectivePrompt.size();
    const std::size_t capacity = effectivePrompt.size() +
        std::min(available, options.maxNewTokens);
    Result<KeyValueCache> cacheResult =
        KeyValueCache::Create(config, capacity);
    if (!cacheResult) {
        return Result<GenerationResult>::Failure(cacheResult.Error());
    }
    KeyValueCache cache = std::move(cacheResult).Value();

    Result<Tensor> promptTensor = MakeTokenTensor(effectivePrompt);
    if (!promptTensor) {
        return Result<GenerationResult>::Failure(promptTensor.Error());
    }
    Result<Logits> prefillLogits =
        model.ForwardNextTokenWithCache(promptTensor.Value(), cache);
    if (!prefillLogits) {
        return Result<GenerationResult>::Failure(prefillLogits.Error());
    }

    const std::size_t vocabularySize = vocabulary.Size();
    const std::size_t rowOffset = 0U;

    const TokenId eosId =
        vocabulary.SpecialTokenId(SpecialToken::Eos);
    std::vector<TokenId> candidateTokens;
    try {
        candidateTokens.reserve(vocabularySize);
    } catch (const std::bad_alloc&) {
        return Result<GenerationResult>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Generation candidate allocation failed"));
    }
    for (std::size_t id = 0; id < vocabularySize; ++id) {
        const TokenId token = static_cast<TokenId>(id);
        const bool special = vocabulary.IsSpecialToken(token);
        const bool isEos = options.stopOnEndOfSequence && token == eosId;
        const bool isExplicitStop =
            ContainsToken(options.stopTokenIds, token);
        if (special && !options.allowSpecialTokens && !isEos &&
            !isExplicitStop) {
            continue;
        }
        candidateTokens.push_back(token);
    }
    if (candidateTokens.empty()) {
        return Result<GenerationResult>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "No candidate tokens are available for generation"));
    }

    SamplingParameters sampling;
    sampling.temperature = options.temperature;
    sampling.topK = options.topK;
    sampling.topP = options.topP;
    SamplingRandom random(options.seed);

    GenerationResult result;
    result.promptTokenIds = effectivePrompt;
    result.modelForwardCalls = 1U;
    result.stopReason = StopReason::MaximumLength;

    while (result.generatedTokenIds.size() < options.maxNewTokens) {
        if (cache.Position() >= cache.Capacity()) {
            result.stopReason = StopReason::ContextLimit;
            break;
        }
        Result<TokenId> nextResult = SelectNextToken(
            prefillLogits.Value().Values(), rowOffset, vocabularySize,
            candidateTokens, sampling, random);
        if (!nextResult) {
            return Result<GenerationResult>::Failure(nextResult.Error());
        }
        const TokenId nextToken = nextResult.Value();

        if (options.stopOnEndOfSequence && nextToken == eosId) {
            result.stopReason = StopReason::EndOfSequence;
            result.stopToken = nextToken;
            break;
        }
        if (ContainsToken(options.stopTokenIds, nextToken)) {
            result.stopReason = StopReason::StopToken;
            result.stopToken = nextToken;
            break;
        }

        Result<std::string> pieceResult =
            tokenizer.Decode(std::vector<TokenId>{nextToken});
        if (!pieceResult) {
            return Result<GenerationResult>::Failure(pieceResult.Error());
        }
        if (tokenCallback) {
            const Status callbackStatus =
                tokenCallback(nextToken, pieceResult.Value());
            if (!callbackStatus) {
                return Result<GenerationResult>::Failure(callbackStatus);
            }
        }
        result.generatedTokenIds.push_back(nextToken);

        if (result.generatedTokenIds.size() >= options.maxNewTokens) {
            result.stopReason = StopReason::MaximumLength;
            break;
        }
        if (cache.Position() + 1U >= cache.Capacity()) {
            result.stopReason = StopReason::ContextLimit;
            break;
        }

        Result<Tensor> stepTensor =
            MakeTokenTensor(std::vector<TokenId>{nextToken});
        if (!stepTensor) {
            return Result<GenerationResult>::Failure(stepTensor.Error());
        }
        Result<Logits> stepLogits =
            model.ForwardNextTokenWithCache(stepTensor.Value(), cache);
        if (!stepLogits) {
            return Result<GenerationResult>::Failure(stepLogits.Error());
        }
        ++result.modelForwardCalls;
        prefillLogits = std::move(stepLogits);
    }

    result.finalContextTokens =
        result.promptTokenIds.size() + result.generatedTokenIds.size();
    Result<std::string> textResult =
        tokenizer.Decode(result.generatedTokenIds);
    if (!textResult) {
        return Result<GenerationResult>::Failure(textResult.Error());
    }
    result.generatedText = std::move(textResult).Value();
    return Result<GenerationResult>::Success(std::move(result));
}

}  // namespace alaitake
