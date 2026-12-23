#include "Model/Transformer/TransformerStack/TransformerStack.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

void AppendPointerRange(std::vector<const Tensor*>& destination,
                        const std::vector<const Tensor*>& source) {
    destination.insert(destination.end(), source.begin(), source.end());
}

void AppendMutablePointerRange(std::vector<Tensor*>& destination,
                               const std::vector<Tensor*>& source) {
    destination.insert(destination.end(), source.begin(), source.end());
}

}  // namespace

Result<TransformerStack> TransformerStack::Create(
    const ModelConfig& config,
    ParameterInitializer& initializer) {
    const Status configStatus = config.Validate();
    if (!configStatus) {
        return Result<TransformerStack>::Failure(configStatus);
    }

    std::vector<TransformerBlock> layers;
    layers.reserve(config.transformerLayers);
    for (std::size_t layer = 0; layer < config.transformerLayers;
         ++layer) {
        Result<TransformerBlock> blockResult =
            TransformerBlock::Create(config, initializer);
        if (!blockResult) {
            return Result<TransformerStack>::Failure(blockResult.Error());
        }
        layers.push_back(std::move(blockResult).Value());
    }
    return Result<TransformerStack>::Success(
        TransformerStack(std::move(layers)));
}

TransformerStack::TransformerStack(std::vector<TransformerBlock> layers)
    : mLayers(std::move(layers)) {}

Result<Tensor> TransformerStack::Forward(const Tensor& input) const {
    if (!IsFloatingDataType(input.Type())) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Transformer stack requires a Float32 or Float64 input"));
    }
    if (input.Shape().Rank() != 3U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Transformer stack input must have shape {batch, sequence, embeddingDimension}"));
    }
    if (mLayers.empty()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Transformer stack contains no layers"));
    }

    Tensor hidden = input;
    for (const TransformerBlock& layer : mLayers) {
        Result<Tensor> output = layer.Forward(hidden);
        if (!output) {
            return Result<Tensor>::Failure(output.Error());
        }
        hidden = std::move(output).Value();
    }
    return Result<Tensor>::Success(std::move(hidden));
}

Result<Tensor> TransformerStack::ForwardWithCache(
    const Tensor& input,
    KeyValueCache& cache) const {
    if (!IsFloatingDataType(input.Type())) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Transformer stack requires a Float32 or Float64 input"));
    }
    if (input.Shape().Rank() != 3U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Transformer stack input must have shape {batch, sequence, embeddingDimension}"));
    }
    if (input.Shape().Dimension(0) != 1U) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Cached Transformer execution supports a single sequence only"));
    }
    if (mLayers.empty()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Transformer stack contains no layers"));
    }
    if (cache.LayerCount() != mLayers.size()) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Key/value cache layer count does not match the Transformer stack"));
    }

    const std::size_t pastLength = cache.Position();
    Tensor hidden = input;
    for (std::size_t layerIndex = 0; layerIndex < mLayers.size();
         ++layerIndex) {
        Result<Tensor> output = mLayers[layerIndex].ForwardWithCache(
            hidden, cache.KeyStorage(layerIndex),
            cache.ValueStorage(layerIndex), pastLength);
        if (!output) {
            return Result<Tensor>::Failure(output.Error());
        }
        hidden = std::move(output).Value();
    }
    return Result<Tensor>::Success(std::move(hidden));
}

std::size_t TransformerStack::LayerCount() const noexcept {
    return mLayers.size();
}

std::size_t TransformerStack::ParameterCount() const noexcept {
    std::size_t count = 0;
    for (const TransformerBlock& layer : mLayers) {
        count += layer.ParameterCount();
    }
    return count;
}

std::vector<const Tensor*> TransformerStack::ParameterTensors() const {
    std::vector<const Tensor*> tensors;
    for (const TransformerBlock& layer : mLayers) {
        AppendPointerRange(tensors, layer.ParameterTensors());
    }
    return tensors;
}

std::vector<Tensor*> TransformerStack::MutableParameterTensors() {
    std::vector<Tensor*> tensors;
    for (TransformerBlock& layer : mLayers) {
        AppendMutablePointerRange(tensors,
                                  layer.MutableParameterTensors());
    }
    return tensors;
}

}  // namespace alaitake
