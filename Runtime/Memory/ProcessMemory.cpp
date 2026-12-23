#include "Runtime/Memory/ProcessMemory.h"

#include <cstdint>
#include <fstream>
#include <limits>
#include <string>

namespace alaitake {
namespace {

bool ParseKilobytes(const std::string& line,
                    std::uint64_t& bytes) noexcept {
    const std::size_t colon = line.find(':');
    if (colon == std::string::npos) {
        return false;
    }
    std::size_t position = colon + 1U;
    while (position < line.size() &&
           (line[position] == ' ' || line[position] == '\t')) {
        ++position;
    }
    std::uint64_t kilobytes = 0U;
    bool sawDigit = false;
    while (position < line.size() && line[position] >= '0' &&
           line[position] <= '9') {
        sawDigit = true;
        const std::uint64_t digit =
            static_cast<std::uint64_t>(line[position] - '0');
        if (kilobytes >
            (std::numeric_limits<std::uint64_t>::max() - digit) / 10U) {
            return false;
        }
        kilobytes = kilobytes * 10U + digit;
        ++position;
    }
    if (!sawDigit ||
        kilobytes > std::numeric_limits<std::uint64_t>::max() / 1024U) {
        return false;
    }
    bytes = kilobytes * 1024U;
    return true;
}

}  // namespace

ProcessMemoryUsage QueryProcessMemoryUsage() noexcept {
    ProcessMemoryUsage usage;
    try {
        std::ifstream status("/proc/self/status");
        if (!status) {
            return usage;
        }
        bool foundResident = false;
        bool foundPeak = false;
        std::string line;
        while (std::getline(status, line)) {
            if (line.rfind("VmRSS:", 0U) == 0U) {
                foundResident =
                    ParseKilobytes(line, usage.residentBytes);
            } else if (line.rfind("VmHWM:", 0U) == 0U) {
                foundPeak =
                    ParseKilobytes(line, usage.peakResidentBytes);
            }
            if (foundResident && foundPeak) {
                break;
            }
        }
        usage.available = foundResident && foundPeak;
    } catch (...) {
        usage = ProcessMemoryUsage{};
    }
    return usage;
}

}  // namespace alaitake
