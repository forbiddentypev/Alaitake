#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Model/ModelConfig.h"
#include "Model/Parameters/Initialization/ParameterInitializer.h"
#include "Model/Transformer/Attention/MultiHeadAttention.h"
#include "Model/Transformer/FeedForward/FeedForward.h"
#include "Model/Transformer/Normalization/LayerNormalization.h"

#include <cstddef>
#include <vector>

namespace alaitake {

// Pre-normalization Transformer block:
//   x = x + MultiHeadAttention(LayerNormalization(x))
//   x = x + FeedForward(LayerNormalization(x))
class TransformerBlock {
public:
    static Result<TransformerBlock> Create(
        const ModelConfig& config,
        ParameterInitializer& initializer);

    Result<Tensor> Forward(const Tensor& input) const;
    Result<Tensor> ForwardWithCache(const Tensor& input,
                                    Tensor& keyCache,
                                    Tensor& valueCache,
                                    std::size_t pastLength) const;

    std::size_t EmbeddingDimension() const noexcept;
    std::size_t ParameterCount() const noexcept;
    std::vector<const Tensor*> ParameterTensors() const;
    std::vector<Tensor*> MutableParameterTensors();

private:
    TransformerBlock(LayerNormalization attentionNormalization,
                     MultiHeadAttention attention,
                     LayerNormalization feedForwardNormalization,
                     FeedForward feedForward);

    LayerNormalization mAttentionNormalization;
    MultiHeadAttention mAttention;
    LayerNormalization mFeedForwardNormalization;
    FeedForward mFeedForward;
};

}  // namespace alaitake
