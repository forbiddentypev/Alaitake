#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace alaitake {

enum class OperatingSystem {
    Unknown,
    Linux,
    Android,
    MacOS,
    Windows,
};

enum class Architecture {
    Unknown,
    X86,
    X86_64,
    Arm32,
    Arm64,
};

OperatingSystem DetectOperatingSystem() noexcept;
Architecture DetectArchitecture() noexcept;

std::string_view ToString(OperatingSystem operatingSystem) noexcept;
std::string_view ToString(Architecture architecture) noexcept;

std::string_view CompilerName() noexcept;
std::string_view CppStandardName() noexcept;

std::size_t PointerSize() noexcept;
bool IsDebugBuild() noexcept;

std::string PlatformSummary();

}  // namespace alaitake
