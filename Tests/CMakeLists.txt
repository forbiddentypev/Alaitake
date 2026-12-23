add_executable(AlaitakeCoreTests
  Core/CoreTests.cpp
  Core/NumericalTests.cpp
  TestHarness.cpp
  TestHarness.h
)

target_include_directories(AlaitakeCoreTests PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeCoreTests PRIVATE AlaitakeCore AlaitakeBuildOptions)

add_test(NAME CoreTests COMMAND AlaitakeCoreTests)

add_executable(AlaitakeTrainingTests
  Training/TrainingPipelineTests.cpp
  Training/InstructionTests.cpp
  Training/NumericalRegressionTests.cpp
  Training/TrainingTests.cpp
  TestHarness.cpp
  TestHarness.h
)

target_include_directories(AlaitakeTrainingTests PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeTrainingTests PRIVATE AlaitakeTraining AlaitakeBuildOptions)

add_test(NAME TrainingTests COMMAND AlaitakeTrainingTests)

add_executable(AlaitakeTokenizationTests
  Tokenization/TokenizationTests.cpp
  TestHarness.cpp
  TestHarness.h
)

target_include_directories(AlaitakeTokenizationTests PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeTokenizationTests PRIVATE AlaitakeModel AlaitakeBuildOptions)

add_test(NAME TokenizationTests COMMAND AlaitakeTokenizationTests)

add_executable(AlaitakeModelTests
  Model/ModelTests.cpp
  TestHarness.cpp
  TestHarness.h
)

target_include_directories(AlaitakeModelTests PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeModelTests PRIVATE AlaitakeModel AlaitakeBuildOptions)

add_test(NAME ModelTests COMMAND AlaitakeModelTests)

add_executable(AlaitakeRuntimeTests
  Runtime/RuntimeTests.cpp
  TestHarness.cpp
  TestHarness.h
)

target_include_directories(AlaitakeRuntimeTests PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeRuntimeTests PRIVATE AlaitakeRuntime AlaitakeBuildOptions)

add_test(NAME RuntimeTests COMMAND AlaitakeRuntimeTests)

add_executable(AlaitakeApiTests
  API/ApiTests.cpp
  TestHarness.cpp
  TestHarness.h
)
target_include_directories(AlaitakeApiTests PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeApiTests PRIVATE AlaitakeSDK AlaitakeTraining AlaitakeBuildOptions)
add_test(NAME ApiTests COMMAND AlaitakeApiTests)
