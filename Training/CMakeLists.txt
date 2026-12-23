add_library(AlaitakeTraining STATIC
  Gradients/ComputationalGraph.cpp
  Gradients/ComputationalGraph.h
  Gradients/GradientCheck.cpp
  Gradients/GradientCheck.h
  Gradients/GradientClipping.cpp
  Gradients/GradientClipping.h
  Optimization/AdamW.cpp
  Optimization/AdamW.h
  Optimization/LearningRateScheduler.cpp
  Optimization/LearningRateScheduler.h
)

target_include_directories(AlaitakeTraining PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeTraining
  PUBLIC AlaitakeCore
  PRIVATE AlaitakeBuildOptions AlaitakeModel
)
