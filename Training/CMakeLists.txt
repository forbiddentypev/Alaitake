# Reserved as an interface target until the Training subsystem is implemented.
add_library(AlaitakeTraining INTERFACE)
target_include_directories(AlaitakeTraining INTERFACE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeTraining INTERFACE AlaitakeModel)
