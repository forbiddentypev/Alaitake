#include "Runtime/Core/RuntimeTypes.h"

#include <cmath>
#include <cstddef>

namespace alaitake {

Status ValidateRuntimeLimits(const RuntimeLimits& limits) {
    if (limits.maximumCheckpointBytes == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Maximum checkpoint size must be greater than zero");
    }
    if (limits.maximumMemoryBytes == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Maximum runtime memory budget must be greater than zero");
    }
    if (limits.maximumNewTokens == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Maximum generation length limit must be greater than zero");
    }
    return Status::Ok();
}

std::string_view ToString(StopReason reason) noexcept {
    switch (reason) {
        case StopReason::EndOfSequence:
            return "end-of-sequence";
        case StopReason::StopToken:
            return "stop-token";
        case StopReason::MaximumLength:
            return "maximum-length";
        case StopReason::ContextLimit:
            return "context-limit";
    }
    return "unknown";
}

Status ValidateGenerationOptions(const GenerationOptions& options,
                                 const RuntimeLimits& limits,
                                 std::size_t vocabularySize) {
    if (vocabularySize == 0U) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Vocabulary size must be greater than zero");
    }
    if (options.maxNewTokens == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "maxNewTokens must be greater than zero");
    }
    if (options.maxNewTokens > limits.maximumNewTokens) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "maxNewTokens exceeds the configured runtime limit");
    }
    if (!std::isfinite(options.temperature) || options.temperature < 0.0) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Temperature must be finite and non-negative");
    }
    if (!std::isfinite(options.topP) || options.topP <= 0.0 ||
        options.topP > 1.0) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Top-p must be finite and within (0, 1]");
    }
    for (const TokenId tokenId : options.stopTokenIds) {
        if (static_cast<std::size_t>(tokenId) >= vocabularySize) {
            return Status::Failure(
                ErrorCode::OutOfRange,
                "Stop token ID is outside the model vocabulary");
        }
    }
    return Status::Ok();
}

}  // namespace alaitake
