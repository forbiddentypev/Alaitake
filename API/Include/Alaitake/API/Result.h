#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace alaitake::api {

enum class ErrorCode {
    Ok = 0,
    InvalidArgument,
    OutOfRange,
    NotFound,
    Conflict,
    IoFailure,
    OutOfMemory,
    NotSupported,
    Cancelled,
    InternalError,
};

// Machine-readable lowercase diagnostic code used in JSON error responses.
std::string_view ToString(ErrorCode code) noexcept;

struct Error {
    ErrorCode code = ErrorCode::Ok;
    std::string message;

    bool IsOk() const noexcept {
        return code == ErrorCode::Ok;
    }

    explicit operator bool() const noexcept {
        return IsOk();
    }

    std::string ToString() const;

    static Error Ok() {
        return Error{};
    }

    static Error Make(ErrorCode code, std::string diagnostic);
};

// Holds either a value or an explicit API error. Failure requires a non-Ok
// error code; success values can be moved out with Value().
template <typename T>
class Result {
public:
    static Result Success(T value) {
        return Result(std::in_place, std::move(value));
    }

    static Result Failure(Error error) {
        if (error.IsOk()) {
            error = Error::Make(ErrorCode::InternalError,
                                "Failure result requires a non-Ok error");
        }
        return Result(std::nullopt, std::move(error));
    }

    bool IsOk() const noexcept {
        return mValue.has_value();
    }

    explicit operator bool() const noexcept {
        return IsOk();
    }

    T& Value() & {
        EnsureValue();
        return *mValue;
    }

    const T& Value() const& {
        EnsureValue();
        return *mValue;
    }

    T&& Value() && {
        EnsureValue();
        return std::move(*mValue);
    }

    Error& GetError() & {
        EnsureError();
        return mError;
    }

    const Error& GetError() const& {
        EnsureError();
        return mError;
    }

private:
    Result(std::in_place_t, T value)
        : mValue(std::move(value)) {}

    Result(std::nullopt_t, Error error)
        : mError(std::move(error)) {}

    void EnsureValue() const {
        if (!mValue.has_value()) {
            throw std::logic_error("API result does not contain a value");
        }
    }

    void EnsureError() const {
        if (mError.IsOk()) {
            throw std::logic_error("API result does not contain an error");
        }
    }

    std::optional<T> mValue;
    Error mError;
};

}  // namespace alaitake::api
