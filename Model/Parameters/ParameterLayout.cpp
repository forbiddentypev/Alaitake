#include "Model/Parameters/ParameterLayout.h"

#include <cstddef>
#include <vector>

namespace alaitake {
namespace {

constexpr std::size_t kBlockParameterTensorCount = 16U;

}  // namespace

std::vector<std::vector<std::size_t>> ExpectedParameterShapes(
    const ModelConfig& config) {
    std::vector<std::vector<std::size_t>> shapes;
    const std::size_t layerCount = config.transformerLayers;
    shapes.reserve(6U + layerCount * kBlockParameterTensorCount);
    const std::size_t embeddingDimension = config.embeddingDimension;
    const std::size_t feedForwardDimension = config.feedForwardDimension;
    const std::size_t vocabularySize = config.vocabularySize;
    const std::size_t contextLength = config.contextLength;

    shapes.push_back({vocabularySize, embeddingDimension});
    shapes.push_back({contextLength, embeddingDimension});
    for (std::size_t layer = 0; layer < layerCount; ++layer) {
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension, embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension, embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension, embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension, embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension, feedForwardDimension});
        shapes.push_back({feedForwardDimension});
        shapes.push_back({feedForwardDimension, embeddingDimension});
        shapes.push_back({embeddingDimension});
    }
    shapes.push_back({embeddingDimension});
    shapes.push_back({embeddingDimension});
    shapes.push_back({embeddingDimension, vocabularySize});
    shapes.push_back({vocabularySize});
    return shapes;
}

}  // namespace alaitake
