#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Model/Inference/KeyValueCache.h"
#include "Model/ModelConfig.h"
#include "Model/Parameters/Initialization/ParameterInitializer.h"
#include "Model/Transformer/TransformerBlock/TransformerBlock.h"

#include <cstddef>
#include <vector>

namespace alaitake {

// Executes a configured sequence of Transformer blocks in order.
class TransformerStack {
public:
    static Result<TransformerStack> Create(
        const ModelConfig& config,
        ParameterInitializer& initializer);

    Result<Tensor> Forward(const Tensor& input) const;
    Result<Tensor> ForwardWithCache(const Tensor& input,
                                    KeyValueCache& cache) const;

    std::size_t LayerCount() const noexcept;
    std::size_t ParameterCount() const noexcept;
    std::vector<const Tensor*> ParameterTensors() const;
    std::vector<Tensor*> MutableParameterTensors();

private:
    explicit TransformerStack(std::vector<TransformerBlock> layers);

    std::vector<TransformerBlock> mLayers;
};

}  // namespace alaitake
