#include "Alaitake/API/Result.h"
#include "Alaitake/API/Streaming.h"
#include "Alaitake/API/Types.h"

#include <atomic>
#include <utility>

namespace alaitake::api {

std::string_view ToString(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::Ok:
            return "ok";
        case ErrorCode::InvalidArgument:
            return "invalid_argument";
        case ErrorCode::OutOfRange:
            return "out_of_range";
        case ErrorCode::NotFound:
            return "not_found";
        case ErrorCode::Conflict:
            return "conflict";
        case ErrorCode::IoFailure:
            return "io_failure";
        case ErrorCode::OutOfMemory:
            return "out_of_memory";
        case ErrorCode::NotSupported:
            return "not_supported";
        case ErrorCode::Cancelled:
            return "cancelled";
        case ErrorCode::InternalError:
            return "internal_error";
    }
    return "internal_error";
}

std::string Error::ToString() const {
    std::string result(api::ToString(code));
    if (!message.empty()) {
        result += ": ";
        result += message;
    }
    return result;
}

Error Error::Make(ErrorCode code, std::string diagnostic) {
    if (code == ErrorCode::Ok) {
        code = ErrorCode::InternalError;
        if (diagnostic.empty()) {
            diagnostic = "Failure error requires a non-Ok error code";
        }
    }
    return Error{code, std::move(diagnostic)};
}

std::string_view ToString(ContextOverflowPolicy policy) noexcept {
    switch (policy) {
        case ContextOverflowPolicy::Reject:
            return "reject";
        case ContextOverflowPolicy::TruncateOldest:
            return "truncate";
    }
    return "truncate";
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
    return "maximum-length";
}

std::string_view ToString(ChatRole role) noexcept {
    switch (role) {
        case ChatRole::System:
            return "system";
        case ChatRole::User:
            return "user";
        case ChatRole::Assistant:
            return "assistant";
    }
    return "user";
}

CancellationToken::CancellationToken()
    : mCancelled(std::make_shared<std::atomic_bool>(false)) {}

void CancellationToken::Cancel() const noexcept {
    if (mCancelled != nullptr) {
        mCancelled->store(true, std::memory_order_release);
    }
}

bool CancellationToken::IsCancelled() const noexcept {
    return mCancelled != nullptr &&
           mCancelled->load(std::memory_order_acquire);
}

}  // namespace alaitake::api
