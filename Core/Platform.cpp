#include "Core/Platform.h"

#include <sstream>

namespace alaitake {
namespace {

constexpr std::size_t kBitsPerByte = 8;

}  // namespace

OperatingSystem DetectOperatingSystem() noexcept {
#if defined(__ANDROID__)
    return OperatingSystem::Android;
#elif defined(__linux__)
    return OperatingSystem::Linux;
#elif defined(__APPLE__)
    return OperatingSystem::MacOS;
#elif defined(_WIN32)
    return OperatingSystem::Windows;
#else
    return OperatingSystem::Unknown;
#endif
}

Architecture DetectArchitecture() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return Architecture::X86_64;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return Architecture::Arm64;
#elif defined(__i386__) || defined(_M_IX86)
    return Architecture::X86;
#elif defined(__arm__) || defined(_M_ARM)
    return Architecture::Arm32;
#else
    return Architecture::Unknown;
#endif
}

std::string_view ToString(OperatingSystem operatingSystem) noexcept {
    switch (operatingSystem) {
        case OperatingSystem::Linux:
            return "Linux";
        case OperatingSystem::Android:
            return "Android";
        case OperatingSystem::MacOS:
            return "macOS";
        case OperatingSystem::Windows:
            return "Windows";
        case OperatingSystem::Unknown:
            return "Unknown";
    }
    return "Unknown";
}

std::string_view ToString(Architecture architecture) noexcept {
    switch (architecture) {
        case Architecture::X86:
            return "x86";
        case Architecture::X86_64:
            return "x86-64";
        case Architecture::Arm32:
            return "ARM32";
        case Architecture::Arm64:
            return "ARM64";
        case Architecture::Unknown:
            return "Unknown";
    }
    return "Unknown";
}

std::string_view CompilerName() noexcept {
#if defined(__clang__)
    return "Clang";
#elif defined(__GNUC__)
    return "GCC";
#elif defined(_MSC_VER)
    return "MSVC";
#else
    return "Unknown";
#endif
}

std::string_view CppStandardName() noexcept {
#if defined(_MSVC_LANG)
    constexpr long kCppStandard = _MSVC_LANG;
#else
    constexpr long kCppStandard = __cplusplus;
#endif
    if (kCppStandard >= 202302L) {
        return "C++23";
    }
    if (kCppStandard >= 202002L) {
        return "C++20";
    }
    if (kCppStandard >= 201703L) {
        return "C++17";
    }
    if (kCppStandard >= 201402L) {
        return "C++14";
    }
    if (kCppStandard >= 201103L) {
        return "C++11";
    }
    return "Unknown";
}

std::size_t PointerSize() noexcept {
    return sizeof(void*);
}

bool IsDebugBuild() noexcept {
#if defined(NDEBUG)
    return false;
#else
    return true;
#endif
}

std::string PlatformSummary() {
    std::ostringstream summary;
    summary << ToString(DetectOperatingSystem()) << " / "
            << ToString(DetectArchitecture()) << " / "
            << CompilerName() << " / "
            << (PointerSize() * kBitsPerByte) << "-bit / "
            << (IsDebugBuild() ? "Debug" : "Release");
    return summary.str();
}

}  // namespace alaitake
