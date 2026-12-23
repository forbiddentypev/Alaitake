#pragma once

#include "Core/Numerical/DataType.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Model/ModelConfig.h"

#include <cstddef>
#include <vector>

namespace alaitake {

class AlaitakeModel;
class TransformerStack;

// Per-layer key/value cache for incremental autoregressive decoding. Keys and
// values are stored for a single sequence, one row per processed position.
// The cache can be reset and reused without reallocating its tensor storage.
class KeyValueCache {
public:
    static Result<KeyValueCache> Create(const ModelConfig& config);
    static Result<KeyValueCache> Create(const ModelConfig& config,
                                        std::size_t capacity);

    void Reset() noexcept;

    std::size_t Capacity() const noexcept;
    std::size_t Position() const noexcept;
    std::size_t Remaining() const noexcept;
    std::size_t LayerCount() const noexcept;
    std::size_t EmbeddingDimension() const noexcept;
    DataType Type() const noexcept;
    std::size_t MemoryBytes() const noexcept;

private:
    struct LayerCache {
        Tensor Keys;
        Tensor Values;
    };

    KeyValueCache(std::size_t contextLength,
                  std::size_t layerCount,
                  std::size_t embeddingDimension,
                  DataType type,
                  std::vector<LayerCache> layers);

    Status ValidateFor(const ModelConfig& config) const;
    void Advance(std::size_t tokenCount) noexcept;
    Tensor& KeyStorage(std::size_t layerIndex) noexcept;
    Tensor& ValueStorage(std::size_t layerIndex) noexcept;

    friend class AlaitakeModel;
    friend class TransformerStack;

    std::size_t mContextLength = 0;
    std::size_t mLayerCount = 0;
    std::size_t mEmbeddingDimension = 0;
    DataType mType = DataType::Float32;
    std::size_t mPosition = 0;
    std::vector<LayerCache> mLayers;
};

}  // namespace alaitake
