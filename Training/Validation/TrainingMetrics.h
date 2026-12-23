#pragma once

#include <cstddef>
#include <functional>
#include <string>

namespace alaitake {

// Metrics recorded after one completed optimizer step.
struct TrainingStepMetrics {
    std::size_t step = 0;  // One-based count of completed optimizer steps.
    std::size_t epoch = 0;
    std::size_t batchIndex = 0;
    double learningRate = 0.0;
    double loss = 0.0;
    double gradientNorm = 0.0;
    double gradientScale = 1.0;
    bool gradientClipped = false;
};

using TrainingObserver = std::function<void(const TrainingStepMetrics&)>;

std::string FormatTrainingMetrics(const TrainingStepMetrics& metrics);

}  // namespace alaitake
