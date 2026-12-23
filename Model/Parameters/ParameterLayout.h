#pragma once

#include "Model/ModelConfig.h"

#include <cstddef>
#include <vector>

namespace alaitake {

// Canonical parameter tensor layout for a configured model. The order matches
// AlaitakeModel::ParameterTensors and checkpoint serialization.
std::vector<std::vector<std::size_t>> ExpectedParameterShapes(
    const ModelConfig& config);

}  // namespace alaitake
