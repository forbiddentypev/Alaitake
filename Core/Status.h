#pragma once

#include <string>
#include <string_view>

namespace alaitake {

enum class ErrorCode {
    Ok = 0,
    InvalidArgument,
    OutOfRange,
    NotFound,
    IoFailure,
    OutOfMemory,
    NotSupported,
    Cancelled,
    InternalError,
};

std::string_view ToString(ErrorCode code) noexcept;

// Represents either a successful operation or an explicit failure with a
// human-readable diagnostic message.
class Status {
public:
    Status() noexcept = default;

    static Status Ok() noexcept;
    static Status Failure(ErrorCode code, std::string message);

    bool IsOk() const noexcept;
    explicit operator bool() const noexcept;

    ErrorCode Code() const noexcept;
    const std::string& Message() const noexcept;

    std::string ToString() const;

private:
    Status(ErrorCode code, std::string message);

    ErrorCode mCode{ErrorCode::Ok};
    std::string mMessage;
};

}  // namespace alaitake
