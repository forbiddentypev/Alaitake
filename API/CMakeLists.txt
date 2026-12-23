# Reserved as an interface target until the API subsystem is implemented.
add_library(AlaitakeAPI INTERFACE)
target_include_directories(AlaitakeAPI INTERFACE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeAPI INTERFACE AlaitakeRuntime)
