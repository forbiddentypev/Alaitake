#include "Core/Status.h"

#include <utility>

namespace alaitake {

std::string_view ToString(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::Ok:
            return "Ok";
        case ErrorCode::InvalidArgument:
            return "InvalidArgument";
        case ErrorCode::OutOfRange:
            return "OutOfRange";
        case ErrorCode::NotFound:
            return "NotFound";
        case ErrorCode::IoFailure:
            return "IoFailure";
        case ErrorCode::OutOfMemory:
            return "OutOfMemory";
        case ErrorCode::NotSupported:
            return "NotSupported";
        case ErrorCode::Cancelled:
            return "Cancelled";
        case ErrorCode::InternalError:
            return "InternalError";
    }
    return "Unknown";
}

Status::Status(ErrorCode code, std::string message)
    : mCode(code), mMessage(std::move(message)) {}

Status Status::Ok() noexcept {
    return Status();
}

Status Status::Failure(ErrorCode code, std::string message) {
    if (code == ErrorCode::Ok) {
        return Status(ErrorCode::InternalError, "Failure status requires a non-Ok error code");
    }
    return Status(code, std::move(message));
}

bool Status::IsOk() const noexcept {
    return mCode == ErrorCode::Ok;
}

Status::operator bool() const noexcept {
    return IsOk();
}

ErrorCode Status::Code() const noexcept {
    return mCode;
}

const std::string& Status::Message() const noexcept {
    return mMessage;
}

std::string Status::ToString() const {
    if (IsOk()) {
        return "Ok";
    }

    std::string result(alaitake::ToString(mCode));
    if (!mMessage.empty()) {
        result += ": ";
        result += mMessage;
    }
    return result;
}

}  // namespace alaitake
