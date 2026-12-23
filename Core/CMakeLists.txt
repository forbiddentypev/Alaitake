add_library(AlaitakeCore STATIC
  Assert.cpp
  Assert.h
  Log.cpp
  Log.h
  Platform.cpp
  Platform.h
  Result.h
  Status.cpp
  Status.h
  Numerical/DataType.cpp
  Numerical/DataType.h
  Numerical/NumericalStability.cpp
  Numerical/NumericalStability.h
  Numerical/Operations.cpp
  Numerical/Operations.h
  Numerical/Tensor.cpp
  Numerical/Tensor.h
  Numerical/TensorShape.cpp
  Numerical/TensorShape.h
)

target_include_directories(AlaitakeCore PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeCore PRIVATE AlaitakeBuildOptions)
