cmake_minimum_required(VERSION 3.20)

project(Alaitake
  VERSION 0.1.0
  DESCRIPTION "Independently developed general-purpose foundation language model"
  LANGUAGES CXX
)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

option(ALAITAKE_BUILD_TESTS "Build Alaitake automated tests" ON)
option(ALAITAKE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

message(STATUS "Alaitake version: ${PROJECT_VERSION}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Target platform: ${CMAKE_SYSTEM_NAME} (${CMAKE_SYSTEM_PROCESSOR})")
message(STATUS "C++ compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")

add_library(AlaitakeBuildOptions INTERFACE)
target_compile_features(AlaitakeBuildOptions INTERFACE cxx_std_20)

if(MSVC)
  target_compile_options(AlaitakeBuildOptions INTERFACE /W4 /permissive- /Zc:__cplusplus)
  if(ALAITAKE_WARNINGS_AS_ERRORS)
    target_compile_options(AlaitakeBuildOptions INTERFACE /WX)
  endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(AlaitakeBuildOptions INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -Wsign-conversion
    -Wshadow
    -Wformat=2
    -Wundef
    -Wnon-virtual-dtor
    -Wcast-align
    -Wunused
    -Woverloaded-virtual
    -Wold-style-cast
  )
  if(ALAITAKE_WARNINGS_AS_ERRORS)
    target_compile_options(AlaitakeBuildOptions INTERFACE -Werror)
  endif()
endif()

add_subdirectory(Core)
add_subdirectory(Model)
add_subdirectory(Training)
add_subdirectory(Runtime)
add_subdirectory(API)
add_subdirectory(Audio)
add_subdirectory(Evaluation)
add_subdirectory(SDK)
add_subdirectory(Applications)
add_subdirectory(Sandbox)
add_subdirectory(Tools)

if(ALAITAKE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(Tests)
endif()
