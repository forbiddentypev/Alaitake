add_executable(Sandbox
  Main.cpp
  SandboxApplication.cpp
  SandboxApplication.h
)

target_include_directories(Sandbox PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(Sandbox PRIVATE AlaitakeCore AlaitakeAPI AlaitakeBuildOptions)
