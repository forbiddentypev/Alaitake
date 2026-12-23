#pragma once

#include <string_view>

namespace alaitake::detail {

[[noreturn]] void ReportAssertionFailure(std::string_view expression,
                                         std::string_view message,
                                         const char* file,
                                         int line);

}  // namespace alaitake::detail

#if !defined(NDEBUG)

#define ALAITAKE_ASSERT(condition) ALAITAKE_ASSERT_MESSAGE(condition, "")

#define ALAITAKE_ASSERT_MESSAGE(condition, message)                                      \
    do {                                                                                 \
        if (!(condition)) {                                                              \
            ::alaitake::detail::ReportAssertionFailure(#condition, (message), __FILE__,  \
                                                       __LINE__);                        \
        }                                                                                \
    } while (false)

#else

#define ALAITAKE_ASSERT(condition) do { } while (false)
#define ALAITAKE_ASSERT_MESSAGE(condition, message) do { } while (false)

#endif
