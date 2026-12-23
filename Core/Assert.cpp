#include "Core/Assert.h"

#include <cstdlib>
#include <iostream>

namespace alaitake::detail {

void ReportAssertionFailure(std::string_view expression,
                            std::string_view message,
                            const char* file,
                            int line) {
    std::cerr << "Assertion failed: " << expression;
    if (!message.empty()) {
        std::cerr << " (" << message << ')';
    }
    std::cerr << "\n  at " << (file != nullptr ? file : "<unknown>") << ':' << line << '\n';
    std::cerr.flush();
    std::abort();
}

}  // namespace alaitake::detail
