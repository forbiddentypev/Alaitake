#include "Model/ModelConfig.h"

#include <cmath>

namespace alaitake {

std::size_t ModelConfig::HeadDimension() const noexcept {
    if (attentionHeadCount == 0U) {
        return 0U;
    }
    return embeddingDimension / attentionHeadCount;
}

Status ModelConfig::Validate() const {
    if (vocabularySize == 0U) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Vocabulary size must be greater than zero");
    }
    if (embeddingDimension == 0U) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Embedding dimension must be greater than zero");
    }
    if (transformerLayers == 0U) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Transformer depth must be greater than zero");
    }
    if (attentionHeadCount == 0U) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Attention head count must be greater than zero");
    }
    if (embeddingDimension % attentionHeadCount != 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Embedding dimension must be divisible by attention head count");
    }
    if (feedForwardDimension == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Feed-forward dimension must be greater than zero");
    }
    if (contextLength == 0U) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Context length must be greater than zero");
    }
    if (!std::isfinite(layerNormEpsilon) || layerNormEpsilon <= 0.0) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Layer normalization epsilon must be finite and positive");
    }
    if (!std::isfinite(initializationStandardDeviation) ||
        initializationStandardDeviation < 0.0) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Initialization standard deviation must be finite and non-negative");
    }
    if (!IsFloatingDataType(dataType)) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Model data type must be Float32 or Float64");
    }
    if (positionalEncoding != PositionalEncodingType::LearnedAbsolute) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Unsupported positional encoding type");
    }
    switch (feedForwardActivation) {
        case ActivationType::Relu:
        case ActivationType::Gelu:
            break;
        default:
            return Status::Failure(ErrorCode::InvalidArgument,
                                   "Unsupported feed-forward activation");
    }
    return Status::Ok();
}

}  // namespace alaitake
