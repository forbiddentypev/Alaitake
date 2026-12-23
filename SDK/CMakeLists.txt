# Reserved as an interface target until the SDK implementation begins.
add_library(AlaitakeSDK INTERFACE)
target_include_directories(AlaitakeSDK INTERFACE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeSDK INTERFACE AlaitakeAPI)
