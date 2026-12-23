#pragma once

#include <string_view>

namespace alaitake::api {

inline constexpr unsigned int VersionMajor = 1U;
inline constexpr unsigned int VersionMinor = 0U;
inline constexpr unsigned int VersionPatch = 0U;
inline constexpr std::string_view VersionString = "1.0.0";
inline constexpr std::string_view VersionTag = "v1";
inline constexpr std::string_view VersionHeader = "Alaitake-API-Version";

}  // namespace alaitake::api
