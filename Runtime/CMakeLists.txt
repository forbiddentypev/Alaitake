add_library(AlaitakeRuntime STATIC
  Core/RuntimeTypes.cpp
  Core/RuntimeTypes.h
  Generation/TextGenerator.cpp
  Generation/TextGenerator.h
  Generation/TokenSampler.cpp
  Generation/TokenSampler.h
  Inference/InferenceEngine.cpp
  Inference/InferenceEngine.h
  Memory/ProcessMemory.cpp
  Memory/ProcessMemory.h
  Memory/RuntimeMemory.cpp
  Memory/RuntimeMemory.h
  ModelLoader/RuntimeModelLoader.cpp
  ModelLoader/RuntimeModelLoader.h
  Quantization/Int8WeightQuantization.cpp
  Quantization/Int8WeightQuantization.h
  Quantization/QuantizedModelFile.cpp
  Quantization/QuantizedModelFile.h
)

target_include_directories(AlaitakeRuntime PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeRuntime
  PUBLIC AlaitakeModel
  PRIVATE AlaitakeBuildOptions
)
