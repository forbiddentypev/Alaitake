#pragma once

#include "Alaitake/API/Result.h"
#include "Alaitake/API/Types.h"

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>

namespace alaitake::api {

struct GeneratedToken {
    std::string modelId;
    std::size_t index = 0U;
    TokenId tokenId = 0U;
    std::string text;
};

// Shared cancellation state checked before and between generated tokens. A
// cancelled native generation returns ErrorCode::Cancelled.
class CancellationToken {
public:
    CancellationToken();

    void Cancel() const noexcept;
    bool IsCancelled() const noexcept;

private:
    std::shared_ptr<std::atomic_bool> mCancelled;
};

// Returning a non-Ok error aborts generation and propagates that error.
using TokenStreamHandler = std::function<Error(const GeneratedToken&)>;

struct StreamCallbacks {
    TokenStreamHandler onToken;
    CancellationToken cancellation;
};

}  // namespace alaitake::api
