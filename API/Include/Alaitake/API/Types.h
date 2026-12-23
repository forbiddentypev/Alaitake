#pragma once

#include "Alaitake/API/Result.h"
#include "Alaitake/API/Version.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace alaitake::api {

using TokenId = std::uint32_t;

inline constexpr std::size_t DefaultMaximumCheckpointBytes =
    512ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t DefaultMaximumMemoryBytes =
    512ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t DefaultMaximumNewTokens = 4096U;

struct RuntimeLimits {
    std::size_t maximumCheckpointBytes = DefaultMaximumCheckpointBytes;
    std::size_t maximumMemoryBytes = DefaultMaximumMemoryBytes;
    std::size_t maximumNewTokens = DefaultMaximumNewTokens;
};

struct RuntimeConfiguration {
    RuntimeLimits defaultLimits{};
    std::size_t maximumLoadedModels = 32U;
};

struct ModelLoadRequest {
    // Optional stable identifier. Empty derives an identifier from the
    // checkpoint filename. Identifiers use [A-Za-z0-9._-], up to 128 bytes.
    std::string modelId;
    std::string checkpointPath;
    std::string tokenizerPath;
    // When absent, RuntimeConfiguration::defaultLimits applies.
    std::optional<RuntimeLimits> limits;
    bool replaceExisting = false;
};

struct MemoryPlanInfo {
    std::size_t parameterBytes = 0U;
    std::size_t keyValueCacheBytes = 0U;
    std::size_t workspaceBytesEstimate = 0U;
    std::size_t totalBytes = 0U;
};

struct ModelInfo {
    std::string modelId;
    std::size_t vocabularySize = 0U;
    std::size_t embeddingDimension = 0U;
    std::size_t transformerLayers = 0U;
    std::size_t attentionHeadCount = 0U;
    std::size_t feedForwardDimension = 0U;
    std::size_t contextLength = 0U;
    std::string dataType;
    std::string positionalEncoding;
    std::string feedForwardActivation;
    double layerNormEpsilon = 0.0;
    std::size_t parameterCount = 0U;
    std::size_t parameterBytes = 0U;
    std::size_t checkpointBytes = 0U;
    std::uint64_t globalStep = 0U;
    RuntimeLimits limits{};
    MemoryPlanInfo memoryPlan{};
};

struct Capabilities {
    std::vector<std::string> features;
    bool nativeCppApi = true;
    bool httpApi = true;
    bool serverSentEvents = true;
    bool textGeneration = true;
    bool streamingGeneration = true;
    bool conversationalGeneration = true;
    bool tokenization = true;
    bool modelLifecycle = true;
    bool runtimeStatus = true;
    bool capabilityDiscovery = true;
    bool greedyDecoding = true;
    bool temperatureSampling = true;
    bool topKSampling = true;
    bool topPSampling = true;
    bool configurableStopTokens = true;
    bool contextWindowManagement = true;
    bool memoryPlanning = true;
    bool quantizationInvestigation = true;
};

struct RuntimeStatus {
    bool ready = true;
    std::string apiVersion = std::string(VersionString);
    std::size_t loadedModelCount = 0U;
    std::vector<std::string> loadedModelIds;
    bool processMemoryAvailable = false;
    std::uint64_t residentBytes = 0U;
    std::uint64_t peakResidentBytes = 0U;
};

struct TokenizeRequest {
    std::string modelId;
    std::string text;
    bool addBeginningOfSequence = false;
    bool addEndOfSequence = false;
    bool parseSpecialTokens = false;
};

struct TokenizeResponse {
    std::string modelId;
    std::vector<TokenId> tokens;
};

struct DetokenizeRequest {
    std::string modelId;
    std::vector<TokenId> tokens;
    bool includeSpecialTokens = false;
};

struct DetokenizeResponse {
    std::string modelId;
    std::string text;
};

enum class ContextOverflowPolicy {
    Reject,
    TruncateOldest,
};

enum class StopReason {
    EndOfSequence,
    StopToken,
    MaximumLength,
    ContextLimit,
};

std::string_view ToString(ContextOverflowPolicy policy) noexcept;
std::string_view ToString(StopReason reason) noexcept;

struct GenerationParameters {
    std::size_t maxNewTokens = 40U;
    double temperature = 0.0;
    std::size_t topK = 0U;
    double topP = 1.0;
    std::uint64_t seed = 20261223ULL;
    bool stopOnEndOfSequence = true;
    bool allowSpecialTokens = false;
    std::vector<TokenId> stopTokenIds;
    ContextOverflowPolicy contextOverflow = ContextOverflowPolicy::TruncateOldest;
};

struct GenerationRequest {
    std::string modelId;
    std::string prompt;
    GenerationParameters parameters{};
};

struct GenerationResponse {
    std::string modelId;
    std::vector<TokenId> promptTokens;
    std::vector<TokenId> generatedTokens;
    std::string text;
    StopReason stopReason = StopReason::MaximumLength;
    std::optional<TokenId> stopToken;
    std::size_t finalContextTokens = 0U;
    std::size_t modelForwardCalls = 0U;
};

enum class ChatRole {
    System,
    User,
    Assistant,
};

std::string_view ToString(ChatRole role) noexcept;

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::string content;
};

struct ChatCompletionRequest {
    std::string modelId;
    std::vector<ChatMessage> messages;
    GenerationParameters parameters{};
};

struct ChatCompletionResponse {
    std::string modelId;
    std::string content;
    StopReason stopReason = StopReason::MaximumLength;
    std::optional<TokenId> stopToken;
    std::size_t promptTokens = 0U;
    std::size_t generatedTokens = 0U;
    std::size_t finalContextTokens = 0U;
    std::vector<TokenId> generatedTokenIds;
    std::size_t modelForwardCalls = 0U;
};

}  // namespace alaitake::api
