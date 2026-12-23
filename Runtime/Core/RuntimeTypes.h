#pragma once

#include "Core/Status.h"
#include "Model/ModelConfig.h"
#include "Model/Tokenization/Vocabulary.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace alaitake {

inline constexpr std::size_t DefaultMaximumCheckpointBytes =
    512ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t DefaultMaximumMemoryBytes =
    512ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t DefaultMaximumNewTokens = 4096U;

// Resource and generation bounds enforced by the inference runtime.
struct RuntimeLimits {
    std::size_t maximumCheckpointBytes = DefaultMaximumCheckpointBytes;
    std::size_t maximumMemoryBytes = DefaultMaximumMemoryBytes;
    std::size_t maximumNewTokens = DefaultMaximumNewTokens;
};

Status ValidateRuntimeLimits(const RuntimeLimits& limits);

// Validated metadata for a model loaded from a checkpoint.
struct LoadedModelInfo {
    ModelConfig configuration;
    std::size_t parameterCount = 0;
    std::size_t parameterBytes = 0;
    std::size_t checkpointBytes = 0;
    std::uint64_t globalStep = 0;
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

std::string_view ToString(StopReason reason) noexcept;

// Parameters controlling one autoregressive generation request.
// temperature == 0 selects greedy decoding. topK == 0 disables top-k
// filtering; topP == 1 disables top-p filtering.
struct GenerationOptions {
    std::size_t maxNewTokens = 40U;
    double temperature = 0.0;
    std::size_t topK = 0U;
    double topP = 1.0;
    std::uint64_t seed = 20261223ULL;
    bool stopOnEndOfSequence = true;
    bool allowSpecialTokens = false;
    std::vector<TokenId> stopTokenIds;
    ContextOverflowPolicy contextOverflow =
        ContextOverflowPolicy::TruncateOldest;
};

Status ValidateGenerationOptions(const GenerationOptions& options,
                                 const RuntimeLimits& limits,
                                 std::size_t vocabularySize);

// Invoked for each non-stopping generated token in order. Returning a failure
// aborts generation and propagates that failure to the caller.
using TokenCallback = std::function<Status(TokenId, std::string_view)>;

struct GenerationResult {
    std::vector<TokenId> promptTokenIds;
    std::vector<TokenId> generatedTokenIds;
    std::string generatedText;
    StopReason stopReason = StopReason::MaximumLength;
    std::optional<TokenId> stopToken;
    std::size_t finalContextTokens = 0;
    std::size_t modelForwardCalls = 0;
};

}  // namespace alaitake
