#pragma once

#include <cstdint>

namespace alaitake {

struct ProcessMemoryUsage {
    bool available = false;
    std::uint64_t residentBytes = 0U;
    std::uint64_t peakResidentBytes = 0U;
};

// Reads process resident and peak resident memory when the platform exposes
// it (Linux and Android through /proc). Otherwise reports unavailable.
ProcessMemoryUsage QueryProcessMemoryUsage() noexcept;

}  // namespace alaitake
