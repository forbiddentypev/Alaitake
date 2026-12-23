# Reserved as an interface target until the Audio subsystem is implemented.
add_library(AlaitakeAudio INTERFACE)
target_include_directories(AlaitakeAudio INTERFACE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeAudio INTERFACE AlaitakeAPI AlaitakeRuntime)
