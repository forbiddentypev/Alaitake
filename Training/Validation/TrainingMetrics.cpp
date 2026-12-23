#include "Training/Validation/TrainingMetrics.h"

#include <iomanip>
#include <sstream>

namespace alaitake {

std::string FormatTrainingMetrics(const TrainingStepMetrics& metrics) {
    std::ostringstream stream;
    stream << std::setprecision(8)
           << "step=" << metrics.step
           << " epoch=" << metrics.epoch
           << " batch=" << metrics.batchIndex
           << " lr=" << metrics.learningRate
           << " loss=" << metrics.loss
           << " grad_norm=" << metrics.gradientNorm
           << " grad_scale=" << metrics.gradientScale
           << " clipped=" << (metrics.gradientClipped ? "true" : "false");
    return stream.str();
}

}  // namespace alaitake
