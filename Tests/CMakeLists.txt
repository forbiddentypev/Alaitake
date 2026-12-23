add_executable(AlaitakeCoreTests
  Core/CoreTests.cpp
  Core/NumericalTests.cpp
  TestHarness.cpp
  TestHarness.h
)

target_include_directories(AlaitakeCoreTests PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeCoreTests PRIVATE AlaitakeCore AlaitakeBuildOptions)

add_test(NAME CoreTests COMMAND AlaitakeCoreTests)
