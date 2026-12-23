#include "Training/Optimization/LearningRateScheduler.h"

#include <cmath>
#include <utility>

namespace alaitake {
namespace {

constexpr double kPi = 3.14159265358979323846;

}  // namespace

Result<LearningRateScheduler> LearningRateScheduler::Create(
    const LearningRateScheduleConfig& config) {
    if (!std::isfinite(config.initialLearningRate) ||
        !(config.initialLearningRate > 0.0)) {
        return Result<LearningRateScheduler>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Scheduler initialLearningRate must be finite and positive"));
    }
    if (!std::isfinite(config.minimumLearningRate) ||
        config.minimumLearningRate < 0.0 ||
        config.minimumLearningRate > config.initialLearningRate) {
        return Result<LearningRateScheduler>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Scheduler minimumLearningRate must be finite, non-negative, and no greater than initialLearningRate"));
    }
    if (config.totalSteps == 0) {
        return Result<LearningRateScheduler>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Scheduler totalSteps must be greater than zero"));
    }
    if (config.warmupSteps >= config.totalSteps) {
        return Result<LearningRateScheduler>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Scheduler warmupSteps must be less than totalSteps"));
    }

    return Result<LearningRateScheduler>::Success(
        LearningRateScheduler(config));
}

LearningRateScheduler::LearningRateScheduler(LearningRateScheduleConfig config)
    : mConfig(config) {}

double LearningRateScheduler::LearningRateAt(std::size_t step) const noexcept {
    const LearningRateScheduleConfig& config = mConfig;
    if (step < config.warmupSteps) {
        const double progress =
            static_cast<double>(step + 1) / static_cast<double>(config.warmupSteps);
        return config.initialLearningRate * progress;
    }
    if (step >= config.totalSteps) {
        return config.minimumLearningRate;
    }

    const double decaySteps =
        static_cast<double>(config.totalSteps - config.warmupSteps);
    const double progress =
        static_cast<double>(step - config.warmupSteps) / decaySteps;
    const double cosine = 0.5 * (1.0 + std::cos(kPi * progress));
    return config.minimumLearningRate +
           (config.initialLearningRate - config.minimumLearningRate) * cosine;
}

const LearningRateScheduleConfig& LearningRateScheduler::Config() const noexcept {
    return mConfig;
}

}  // namespace alaitake
