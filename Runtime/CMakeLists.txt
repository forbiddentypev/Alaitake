# Reserved as an interface target until the Runtime subsystem is implemented.
add_library(AlaitakeRuntime INTERFACE)
target_include_directories(AlaitakeRuntime INTERFACE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeRuntime INTERFACE AlaitakeModel)
