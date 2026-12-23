#pragma once

#include "Core/Status.h"

#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace alaitake {

// Holds either a successfully produced value or an explicit failure status.
template <typename T>
class Result {
    static_assert(!std::is_same_v<T, Status>,
                  "Result<Status> is not supported; use Status directly");

public:
    static Result Success(T value) {
        return Result(std::move(value));
    }

    static Result Failure(Status status) {
        if (status.IsOk()) {
            status = Status::Failure(ErrorCode::InternalError,
                                     "Result failure requires a non-Ok status");
        }
        return Result(std::move(status));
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

    const Status& Error() const& {
        EnsureError();
        return mError;
    }

private:
    explicit Result(T value)
        : mValue(std::move(value)) {}

    explicit Result(Status error)
        : mError(std::move(error)) {}

    void EnsureValue() const {
        if (!mValue.has_value()) {
            throw std::logic_error("Result does not contain a value");
        }
    }

    void EnsureError() const {
        if (mError.IsOk()) {
            throw std::logic_error("Result does not contain an error");
        }
    }

    std::optional<T> mValue;
    Status mError;
};

}  // namespace alaitake
