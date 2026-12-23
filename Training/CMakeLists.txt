add_library(AlaitakeTraining STATIC
  Checkpoints/Checkpoint.cpp
  Checkpoints/Checkpoint.h
  DataPipeline/DataPipeline.cpp
  DataPipeline/DataPipeline.h
  DataPipeline/TextDataset.cpp
  DataPipeline/TextDataset.h
  Gradients/ComputationalGraph.cpp
  Gradients/ComputationalGraph.h
  Gradients/GradientCheck.cpp
  Gradients/GradientCheck.h
  Gradients/GradientClipping.cpp
  Gradients/GradientClipping.h
  Gradients/GraphInternal.h
  Gradients/ModelOperations.cpp
  InstructionTuning/InstructionDataset.cpp
  InstructionTuning/InstructionDataset.h
  InstructionTuning/InstructionTrainer.cpp
  InstructionTuning/InstructionTrainer.h
  Optimization/AdamW.cpp
  Optimization/AdamW.h
  Optimization/LearningRateScheduler.cpp
  Optimization/LearningRateScheduler.h
  Pretraining/CrossEntropyLoss.cpp
  Pretraining/CrossEntropyLoss.h
  Pretraining/DifferentiableModel.cpp
  Pretraining/DifferentiableModel.h
  Pretraining/Trainer.cpp
  Pretraining/Trainer.h
  Validation/NextTokenEvaluation.cpp
  Validation/NextTokenEvaluation.h
  Validation/TrainingMetrics.cpp
  Validation/TrainingMetrics.h
)

target_include_directories(AlaitakeTraining PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeTraining
  PUBLIC AlaitakeCore AlaitakeModel
  PRIVATE AlaitakeBuildOptions
)
