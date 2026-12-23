#include "Model/Transformer/TransformerBlock/TransformerBlock.h"

#include "Model/Transformer/Residual/ResidualConnection.h"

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

Result<TransformerBlock> TransformerBlock::Create(
    const ModelConfig& config,
    ParameterInitializer& initializer) {
    const Status configStatus = config.Validate();
    if (!configStatus) {
        return Result<TransformerBlock>::Failure(configStatus);
    }

    Result<LayerNormalization> attentionNormalizationResult =
        LayerNormalization::Create(
            config.embeddingDimension, config.layerNormEpsilon,
            config.dataType, initializer);
    if (!attentionNormalizationResult) {
        return Result<TransformerBlock>::Failure(
            attentionNormalizationResult.Error());
    }
    Result<MultiHeadAttention> attentionResult =
        MultiHeadAttention::Create(
            config.embeddingDimension, config.attentionHeadCount,
            config.dataType, config.initializationStandardDeviation,
            initializer);
    if (!attentionResult) {
        return Result<TransformerBlock>::Failure(
            attentionResult.Error());
    }
    Result<LayerNormalization> feedForwardNormalizationResult =
        LayerNormalization::Create(
            config.embeddingDimension, config.layerNormEpsilon,
            config.dataType, initializer);
    if (!feedForwardNormalizationResult) {
        return Result<TransformerBlock>::Failure(
            feedForwardNormalizationResult.Error());
    }
    Result<FeedForward> feedForwardResult = FeedForward::Create(
        config.embeddingDimension, config.feedForwardDimension,
        config.feedForwardActivation, config.dataType,
        config.initializationStandardDeviation, initializer);
    if (!feedForwardResult) {
        return Result<TransformerBlock>::Failure(
            feedForwardResult.Error());
    }

    return Result<TransformerBlock>::Success(TransformerBlock(
        std::move(attentionNormalizationResult).Value(),
        std::move(attentionResult).Value(),
        std::move(feedForwardNormalizationResult).Value(),
        std::move(feedForwardResult).Value()));
}

TransformerBlock::TransformerBlock(
    LayerNormalization attentionNormalization,
    MultiHeadAttention attention,
    LayerNormalization feedForwardNormalization,
    FeedForward feedForward)
    : mAttentionNormalization(std::move(attentionNormalization)),
      mAttention(std::move(attention)),
      mFeedForwardNormalization(std::move(feedForwardNormalization)),
      mFeedForward(std::move(feedForward)) {}

Result<Tensor> TransformerBlock::Forward(const Tensor& input) const {
    Result<Tensor> normalizedAttentionInput =
        mAttentionNormalization.Forward(input);
    if (!normalizedAttentionInput) {
        return Result<Tensor>::Failure(normalizedAttentionInput.Error());
    }

    Result<Tensor> attentionOutput =
        mAttention.Forward(normalizedAttentionInput.Value());
    if (!attentionOutput) {
        return Result<Tensor>::Failure(attentionOutput.Error());
    }
    Result<Tensor> attentionResidual =
        ResidualConnection::Apply(input, attentionOutput.Value());
    if (!attentionResidual) {
        return Result<Tensor>::Failure(attentionResidual.Error());
    }

    Result<Tensor> normalizedFeedForwardInput =
        mFeedForwardNormalization.Forward(attentionResidual.Value());
    if (!normalizedFeedForwardInput) {
        return Result<Tensor>::Failure(
            normalizedFeedForwardInput.Error());
    }
    Result<Tensor> feedForwardOutput =
        mFeedForward.Forward(normalizedFeedForwardInput.Value());
    if (!feedForwardOutput) {
        return Result<Tensor>::Failure(feedForwardOutput.Error());
    }
    return ResidualConnection::Apply(attentionResidual.Value(),
                                    feedForwardOutput.Value());
}

Result<Tensor> TransformerBlock::ForwardWithCache(
    const Tensor& input,
    Tensor& keyCache,
    Tensor& valueCache,
    std::size_t pastLength) const {
    Result<Tensor> normalizedAttentionInput =
        mAttentionNormalization.Forward(input);
    if (!normalizedAttentionInput) {
        return Result<Tensor>::Failure(normalizedAttentionInput.Error());
    }

    Result<Tensor> attentionOutput = mAttention.ForwardWithCache(
        normalizedAttentionInput.Value(), keyCache, valueCache, pastLength);
    if (!attentionOutput) {
        return Result<Tensor>::Failure(attentionOutput.Error());
    }
    Result<Tensor> attentionResidual =
        ResidualConnection::Apply(input, attentionOutput.Value());
    if (!attentionResidual) {
        return Result<Tensor>::Failure(attentionResidual.Error());
    }

    Result<Tensor> normalizedFeedForwardInput =
        mFeedForwardNormalization.Forward(attentionResidual.Value());
    if (!normalizedFeedForwardInput) {
        return Result<Tensor>::Failure(
            normalizedFeedForwardInput.Error());
    }
    Result<Tensor> feedForwardOutput =
        mFeedForward.Forward(normalizedFeedForwardInput.Value());
    if (!feedForwardOutput) {
        return Result<Tensor>::Failure(feedForwardOutput.Error());
    }
    return ResidualConnection::Apply(attentionResidual.Value(),
                                     feedForwardOutput.Value());
}

std::size_t TransformerBlock::EmbeddingDimension() const noexcept {
    return mAttention.EmbeddingDimension();
}

std::size_t TransformerBlock::ParameterCount() const noexcept {
    return mAttentionNormalization.ParameterCount() +
           mAttention.ParameterCount() +
           mFeedForwardNormalization.ParameterCount() +
           mFeedForward.ParameterCount();
}

std::vector<const Tensor*> TransformerBlock::ParameterTensors() const {
    std::vector<const Tensor*> tensors;
    AppendPointerRange(tensors,
                       mAttentionNormalization.ParameterTensors());
    AppendPointerRange(tensors, mAttention.ParameterTensors());
    AppendPointerRange(tensors,
                       mFeedForwardNormalization.ParameterTensors());
    AppendPointerRange(tensors, mFeedForward.ParameterTensors());
    return tensors;
}

std::vector<Tensor*> TransformerBlock::MutableParameterTensors() {
    std::vector<Tensor*> tensors;
    AppendMutablePointerRange(
        tensors, mAttentionNormalization.MutableParameterTensors());
    AppendMutablePointerRange(tensors,
                              mAttention.MutableParameterTensors());
    AppendMutablePointerRange(
        tensors, mFeedForwardNormalization.MutableParameterTensors());
    AppendMutablePointerRange(tensors,
                              mFeedForward.MutableParameterTensors());
    return tensors;
}

}  // namespace alaitake
