#include "Model/Inference/KeyValueCache.h"

#include "Core/Numerical/TensorShape.h"

#include <cstddef>
#include <initializer_list>
#include <utility>
#include <vector>

namespace alaitake {

Result<KeyValueCache> KeyValueCache::Create(const ModelConfig& config) {
    return Create(config, config.contextLength);
}

Result<KeyValueCache> KeyValueCache::Create(const ModelConfig& config,
                                            std::size_t capacity) {
    const Status configStatus = config.Validate();
    if (!configStatus) {
        return Result<KeyValueCache>::Failure(configStatus);
    }
    if (capacity == 0U || capacity > config.contextLength) {
        return Result<KeyValueCache>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Key/value cache capacity must be between one and the model context length"));
    }

    const std::size_t dimensions[] = {capacity, config.embeddingDimension};
    Result<TensorShape> shapeResult = TensorShape::Create(dimensions);
    if (!shapeResult) {
        return Result<KeyValueCache>::Failure(shapeResult.Error());
    }

    std::vector<LayerCache> layers;
    layers.reserve(config.transformerLayers);
    for (std::size_t layer = 0; layer < config.transformerLayers; ++layer) {
        Result<Tensor> keys =
            Tensor::Zeros(config.dataType, shapeResult.Value());
        if (!keys) {
            return Result<KeyValueCache>::Failure(keys.Error());
        }
        Result<Tensor> values =
            Tensor::Zeros(config.dataType, shapeResult.Value());
        if (!values) {
            return Result<KeyValueCache>::Failure(values.Error());
        }
        layers.push_back(LayerCache{std::move(keys).Value(),
                                    std::move(values).Value()});
    }

    return Result<KeyValueCache>::Success(KeyValueCache(
        config.contextLength, config.transformerLayers,
        config.embeddingDimension, config.dataType, std::move(layers)));
}

KeyValueCache::KeyValueCache(std::size_t contextLength,
                             std::size_t layerCount,
                             std::size_t embeddingDimension,
                             DataType type,
                             std::vector<LayerCache> layers)
    : mContextLength(contextLength),
      mLayerCount(layerCount),
      mEmbeddingDimension(embeddingDimension),
      mType(type),
      mLayers(std::move(layers)) {}

void KeyValueCache::Reset() noexcept {
    mPosition = 0;
}

std::size_t KeyValueCache::Capacity() const noexcept {
    if (mLayers.empty()) {
        return 0U;
    }
    return mLayers.front().Keys.Shape().Dimension(0);
}

std::size_t KeyValueCache::Position() const noexcept {
    return mPosition;
}

std::size_t KeyValueCache::Remaining() const noexcept {
    const std::size_t capacity = Capacity();
    return mPosition >= capacity ? 0U : capacity - mPosition;
}

std::size_t KeyValueCache::LayerCount() const noexcept {
    return mLayerCount;
}

std::size_t KeyValueCache::EmbeddingDimension() const noexcept {
    return mEmbeddingDimension;
}

DataType KeyValueCache::Type() const noexcept {
    return mType;
}

std::size_t KeyValueCache::MemoryBytes() const noexcept {
    const std::size_t elementSize = DataTypeSize(mType);
    std::size_t total = 0U;
    for (const LayerCache& layer : mLayers) {
        total += layer.Keys.NumElements() * elementSize;
        total += layer.Values.NumElements() * elementSize;
    }
    return total;
}

Status KeyValueCache::ValidateFor(const ModelConfig& config) const {
    if (mLayerCount != config.transformerLayers ||
        mEmbeddingDimension != config.embeddingDimension ||
        mType != config.dataType || mContextLength != config.contextLength ||
        mLayers.size() != config.transformerLayers) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Key/value cache does not match the model configuration");
    }
    return Status::Ok();
}

void KeyValueCache::Advance(std::size_t tokenCount) noexcept {
    mPosition += tokenCount;
}

Tensor& KeyValueCache::KeyStorage(std::size_t layerIndex) noexcept {
    return mLayers[layerIndex].Keys;
}

Tensor& KeyValueCache::ValueStorage(std::size_t layerIndex) noexcept {
    return mLayers[layerIndex].Values;
}

}  // namespace alaitake
