#pragma once

#include "Runtime/ModelLoader/RuntimeModelLoader.h"

namespace alaitake {

// Versioned inference-only format. Rank-2 parameters use symmetric per-row
// int8 values and float64 scales. Other parameters retain their original type.
// Loading reconstructs floating tensors for the portable reference runtime.
Status SaveQuantizedModel(const LoadedModel& model, const std::string& path);
Result<LoadedModel> LoadQuantizedModel(const std::string& path,
                                       const RuntimeLimits& limits);
bool IsQuantizedModelFile(const std::string& path);

}  // namespace alaitake
