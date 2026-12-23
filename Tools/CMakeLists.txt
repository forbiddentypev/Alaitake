add_executable(TokenizerTool
  TokenizerTool.cpp
)

target_include_directories(TokenizerTool PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(TokenizerTool PRIVATE AlaitakeModel AlaitakeCore AlaitakeBuildOptions)

add_executable(DatasetTool
  DatasetTool.cpp
)

target_include_directories(DatasetTool PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(DatasetTool PRIVATE AlaitakeTraining AlaitakeCore AlaitakeBuildOptions)

add_executable(PretrainingTool
  PretrainingTool.cpp
)

target_include_directories(PretrainingTool PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(PretrainingTool PRIVATE AlaitakeTraining AlaitakeModel AlaitakeCore AlaitakeBuildOptions)

add_executable(RuntimeTool
  RuntimeTool.cpp
)

target_include_directories(RuntimeTool PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(RuntimeTool PRIVATE AlaitakeRuntime AlaitakeBuildOptions)

add_executable(InstructionTool InstructionTool.cpp)
target_include_directories(InstructionTool PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(InstructionTool PRIVATE AlaitakeTraining AlaitakeAPI AlaitakeBuildOptions)

add_executable(InstructionCorpusTool InstructionCorpusTool.cpp)
target_link_libraries(InstructionCorpusTool PRIVATE AlaitakeBuildOptions)

add_executable(TrainingInvestigation TrainingInvestigation.cpp)
target_include_directories(TrainingInvestigation PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(TrainingInvestigation PRIVATE AlaitakeTraining AlaitakeBuildOptions)
