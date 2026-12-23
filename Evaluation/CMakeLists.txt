# Reserved as an interface target until the Evaluation subsystem is implemented.
add_library(AlaitakeEvaluation INTERFACE)
target_include_directories(AlaitakeEvaluation INTERFACE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeEvaluation INTERFACE AlaitakeModel AlaitakeRuntime AlaitakeAPI)
