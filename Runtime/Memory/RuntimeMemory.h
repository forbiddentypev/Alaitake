#pragma once

#include "Core/Result.h"
#include "Model/ModelConfig.h"
#include "Runtime/Core/RuntimeTypes.h"

#include <cstddef>

namespace alaitake {

// Planned memory use for one inference session. Parameter and key/value cache
// sizes are exact for the configured model; workspaceBytesEstimate is a
// conservative planning estimate for transient activation tensors during a
// full-context prefill.
struct RuntimeMemoryPlan {
    std::size_t parameterBytes = 0U;
    std::size_t keyValueCacheBytes = 0U;
    std::size_t workspaceBytesEstimate = 0U;

    std::size_t TotalBytes() const noexcept;
};

Result<RuntimeMemoryPlan> PlanInferenceMemory(const ModelConfig& config,
                                              const RuntimeLimits& limits);

}  // namespace alaitake
