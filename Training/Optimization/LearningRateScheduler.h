#pragma once

#include "Core/Result.h"

#include <cstddef>

namespace alaitake {

struct LearningRateScheduleConfig {
    double initialLearningRate = 1.0e-3;
    double minimumLearningRate = 0.0;
    std::size_t warmupSteps = 0;
    std::size_t totalSteps = 1000;
};

// Linear warmup followed by cosine decay to minimumLearningRate.
class LearningRateScheduler {
public:
    static Result<LearningRateScheduler> Create(
        const LearningRateScheduleConfig& config);

    double LearningRateAt(std::size_t step) const noexcept;
    const LearningRateScheduleConfig& Config() const noexcept;

private:
    explicit LearningRateScheduler(LearningRateScheduleConfig config);

    LearningRateScheduleConfig mConfig;
};

}  // namespace alaitake
