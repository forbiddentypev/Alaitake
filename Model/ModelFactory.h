#pragma once

#include "Core/Result.h"
#include "Model/AlaitakeModel.h"
#include "Model/ModelConfig.h"

#include <cstdint>

namespace alaitake {

// Validates a model configuration and deterministically constructs a complete
// model instance from an explicit random seed.
class ModelFactory {
public:
    static Result<AlaitakeModel> Create(const ModelConfig& config,
                                        std::uint64_t seed);
};

}  // namespace alaitake
