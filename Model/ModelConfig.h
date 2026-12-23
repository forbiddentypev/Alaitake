#pragma once

#include "Core/Numerical/DataType.h"
#include "Core/Status.h"

#include <cstddef>

namespace alaitake {

enum class PositionalEncodingType {
    LearnedAbsolute,
};

enum class ActivationType {
    Relu,
    Gelu,
};

// Central configuration for the decoder-only Transformer model.
struct ModelConfig {
    std::size_t vocabularySize = 512;
    std::size_t embeddingDimension = 64;
    std::size_t transformerLayers = 2;
    std::size_t attentionHeadCount = 4;
    std::size_t feedForwardDimension = 256;
    std::size_t contextLength = 128;
    double layerNormEpsilon = 1.0e-5;
    double initializationStandardDeviation = 0.02;
    DataType dataType = DataType::Float32;
    PositionalEncodingType positionalEncoding =
        PositionalEncodingType::LearnedAbsolute;
    ActivationType feedForwardActivation = ActivationType::Gelu;

    // Only valid after the configuration has passed validation.
    std::size_t HeadDimension() const noexcept;
    Status Validate() const;
};

}  // namespace alaitake
