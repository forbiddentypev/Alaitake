# The model library is reserved as an interface target until the Model
# subsystem translation units are implemented.
add_library(AlaitakeModel INTERFACE)
target_include_directories(AlaitakeModel INTERFACE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeModel INTERFACE AlaitakeCore)
