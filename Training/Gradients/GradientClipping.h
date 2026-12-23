#pragma once

#include "Core/Result.h"
#include "Training/Gradients/ComputationalGraph.h"

#include <vector>

namespace alaitake {

struct GradientClipInfo {
    double totalNorm = 0.0;
    double scale = 1.0;
    bool clipped = false;
};

// Clips gradients in place when their global L2 norm exceeds maxNorm.
Result<GradientClipInfo> ClipGradientsByGlobalNorm(
    const std::vector<Variable>& parameters, double maxNorm);

}  // namespace alaitake
