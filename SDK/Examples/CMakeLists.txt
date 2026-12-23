cmake_minimum_required(VERSION 3.20)
project(AlaitakeExternalExample LANGUAGES CXX)

# Build as an independent consumer of the public SDK target.
set(ALAITAKE_BUILD_TESTS OFF CACHE BOOL "Build Alaitake tests")
add_subdirectory(../.. alaitake EXCLUDE_FROM_ALL)
add_executable(ExternalSdkExample ClientExample.cpp)
target_link_libraries(ExternalSdkExample PRIVATE AlaitakeSDK)
