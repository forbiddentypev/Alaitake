#pragma once

#include "Core/Result.h"
#include "Model/AlaitakeModel.h"
#include "Training/DataPipeline/DataPipeline.h"
#include "Training/Optimization/AdamW.h"
#include "Training/Optimization/LearningRateScheduler.h"
#include "Training/Pretraining/DifferentiableModel.h"
#include "Training/Validation/TrainingMetrics.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace alaitake {

struct TrainingConfig {
    std::size_t totalSteps = 100;
    double gradientClipNorm = 1.0;
    AdamWConfig optimizer;
    LearningRateScheduleConfig schedule;

    Status Validate() const;
};

// Owns a model and its bound differentiable parameters, optimizer state, data
// pipeline, schedule, metrics history, and resumable global step.
class Trainer {
public:
    static Result<Trainer> Create(AlaitakeModel model,
                                  DataPipeline data,
                                  TrainingConfig config,
                                  TrainingObserver observer = {});
    static Result<Trainer> Resume(const std::string& checkpointPath,
                                  DataPipeline data,
                                  TrainingConfig config,
                                  TrainingObserver observer = {});

    Trainer(const Trainer&) = delete;
    Trainer& operator=(const Trainer&) = delete;
    Trainer(Trainer&&) noexcept = default;
    Trainer& operator=(Trainer&&) noexcept = default;
    ~Trainer() = default;

    // Runs optimization steps until config.totalSteps have been completed.
    Status Train();
    // Runs exactly stepCount additional steps without exceeding totalSteps.
    Status TrainSteps(std::size_t stepCount);
    Status SaveCheckpoint(const std::string& path) const;
    Result<double> EvaluateValidationLoss() const;

    const AlaitakeModel& Model() const noexcept;
    AlaitakeModel& Model() noexcept;
    const DataPipeline& Data() const noexcept;
    const TrainingConfig& Config() const noexcept;
    const AdamWOptimizer& Optimizer() const noexcept;
    std::size_t GlobalStep() const noexcept;
    const std::vector<TrainingStepMetrics>& History() const noexcept;

private:
    Status TrainUntil(std::size_t targetStep);

    Trainer(std::unique_ptr<AlaitakeModel> model,
            DifferentiableModel differentiable,
            DataPipeline data,
            TrainingConfig config,
            LearningRateScheduler scheduler,
            AdamWOptimizer optimizer,
            TrainingObserver observer,
            std::size_t globalStep);

    std::unique_ptr<AlaitakeModel> mModel;
    DifferentiableModel mDifferentiable;
    DataPipeline mData;
    TrainingConfig mConfig;
    LearningRateScheduler mScheduler;
    AdamWOptimizer mOptimizer;
    TrainingObserver mObserver;
    std::size_t mGlobalStep = 0;
    std::vector<TrainingStepMetrics> mHistory;
};

}  // namespace alaitake
