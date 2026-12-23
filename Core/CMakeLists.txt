add_library(AlaitakeCore STATIC
  Assert.cpp
  Assert.h
  Log.cpp
  Log.h
  Platform.cpp
  Platform.h
  Status.cpp
  Status.h
)

target_include_directories(AlaitakeCore PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeCore PRIVATE AlaitakeBuildOptions)
