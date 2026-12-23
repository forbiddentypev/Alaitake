#pragma once

#include "Core/Result.h"
#include "Training/Gradients/ComputationalGraph.h"

#include <cstddef>
#include <functional>
#include <vector>

namespace alaitake {

struct GradientCheckOptions {
    double epsilon = 1.0e-3;
    double absoluteTolerance = 1.0e-3;
    double relativeTolerance = 1.0e-2;
};

struct GradientCheckReport {
    double maximumAbsoluteError = 0.0;
    double maximumRelativeError = 0.0;
    std::size_t checkedElementCount = 0;
    bool passed = true;
};

using ScalarLossFunction =
    std::function<Result<Variable>(const std::vector<Variable>& parameters)>;

// Compares reverse-mode gradients against central finite differences. The
// supplied parameters are not modified; cloned parameters are used internally.
Result<GradientCheckReport> CheckGradients(
    const std::vector<Variable>& parameters,
    const ScalarLossFunction& function,
    const GradientCheckOptions& options = {});

}  // namespace alaitake
