add_executable(TokenizerTool
  TokenizerTool.cpp
)

target_include_directories(TokenizerTool PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(TokenizerTool PRIVATE AlaitakeModel AlaitakeCore AlaitakeBuildOptions)
