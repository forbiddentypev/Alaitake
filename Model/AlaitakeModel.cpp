#include "Model/AlaitakeModel.h"

#include <cstdint>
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

AlaitakeModel::AlaitakeModel(ModelConfig config,
                             TokenEmbeddings tokenEmbeddings,
                             PositionalEmbeddings positionalEmbeddings,
                             TransformerStack transformerStack,
                             LayerNormalization finalNormalization,
                             OutputProjection outputProjection)
    : mConfig(std::move(config)),
      mTokenEmbeddings(std::move(tokenEmbeddings)),
      mPositionalEmbeddings(std::move(positionalEmbeddings)),
      mTransformerStack(std::move(transformerStack)),
      mFinalNormalization(std::move(finalNormalization)),
      mOutputProjection(std::move(outputProjection)) {}

Result<Logits> AlaitakeModel::Forward(const Tensor& tokenIds) const {
    if (!tokenIds.IsTyped<std::int32_t>() &&
        !tokenIds.IsTyped<std::int64_t>()) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Model token IDs must be an Int32 or Int64 tensor"));
    }
    if (tokenIds.Shape().Rank() != 2U) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Model token IDs must have shape {batch, sequence}"));
    }
    if (tokenIds.Shape().Dimension(0) == 0U ||
        tokenIds.Shape().Dimension(1) == 0U) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Model token ID batches and sequences must not be empty"));
    }
    if (tokenIds.Shape().Dimension(1) > mConfig.contextLength) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Model input sequence length exceeds the configured context length"));
    }

    Result<Tensor> tokenEmbeddings =
        mTokenEmbeddings.Forward(tokenIds);
    if (!tokenEmbeddings) {
        return Result<Logits>::Failure(tokenEmbeddings.Error());
    }
    Result<Tensor> positionedEmbeddings =
        mPositionalEmbeddings.Apply(tokenEmbeddings.Value());
    if (!positionedEmbeddings) {
        return Result<Logits>::Failure(positionedEmbeddings.Error());
    }
    Result<Tensor> hiddenStates =
        mTransformerStack.Forward(positionedEmbeddings.Value());
    if (!hiddenStates) {
        return Result<Logits>::Failure(hiddenStates.Error());
    }
    Result<Tensor> normalizedHiddenStates =
        mFinalNormalization.Forward(hiddenStates.Value());
    if (!normalizedHiddenStates) {
        return Result<Logits>::Failure(normalizedHiddenStates.Error());
    }
    return mOutputProjection.Forward(normalizedHiddenStates.Value());
}

Result<Logits> AlaitakeModel::ForwardWithCache(
    const Tensor& tokenIds,
    KeyValueCache& cache) const {
    return ForwardCached(tokenIds, cache, false);
}

Result<Logits> AlaitakeModel::ForwardNextTokenWithCache(
    const Tensor& tokenIds, KeyValueCache& cache) const {
    return ForwardCached(tokenIds, cache, true);
}

Result<Logits> AlaitakeModel::ForwardCached(
    const Tensor& tokenIds, KeyValueCache& cache, bool lastOnly) const {
    if (!tokenIds.IsTyped<std::int32_t>() &&
        !tokenIds.IsTyped<std::int64_t>()) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Model token IDs must be an Int32 or Int64 tensor"));
    }
    if (tokenIds.Shape().Rank() != 2U) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Model token IDs must have shape {batch, sequence}"));
    }
    if (tokenIds.Shape().Dimension(0) != 1U) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Cached model execution supports a single sequence only"));
    }
    const std::size_t sequenceLength = tokenIds.Shape().Dimension(1);
    if (sequenceLength == 0U) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Model token sequences must not be empty"));
    }
    const Status cacheStatus = cache.ValidateFor(mConfig);
    if (!cacheStatus) {
        return Result<Logits>::Failure(cacheStatus);
    }
    if (sequenceLength > cache.Remaining()) {
        return Result<Logits>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Model input exceeds the remaining key/value cache capacity"));
    }

    Result<Tensor> tokenEmbeddings =
        mTokenEmbeddings.Forward(tokenIds);
    if (!tokenEmbeddings) {
        return Result<Logits>::Failure(tokenEmbeddings.Error());
    }
    Result<Tensor> positionedEmbeddings =
        mPositionalEmbeddings.Apply(tokenEmbeddings.Value(),
                                    cache.Position());
    if (!positionedEmbeddings) {
        return Result<Logits>::Failure(positionedEmbeddings.Error());
    }
    Result<Tensor> hiddenStates =
        mTransformerStack.ForwardWithCache(positionedEmbeddings.Value(),
                                           cache);
    if (!hiddenStates) {
        return Result<Logits>::Failure(hiddenStates.Error());
    }
    Result<Tensor> normalizedHiddenStates =
        mFinalNormalization.Forward(hiddenStates.Value());
    if (!normalizedHiddenStates) {
        return Result<Logits>::Failure(normalizedHiddenStates.Error());
    }
    Result<Logits> logits = lastOnly
        ? mOutputProjection.ForwardLast(normalizedHiddenStates.Value())
        : mOutputProjection.Forward(normalizedHiddenStates.Value());
    if (!logits) {
        return Result<Logits>::Failure(logits.Error());
    }
    cache.Advance(sequenceLength);
    return logits;
}

const ModelConfig& AlaitakeModel::Configuration() const noexcept {
    return mConfig;
}

DataType AlaitakeModel::Type() const noexcept {
    return mConfig.dataType;
}

std::size_t AlaitakeModel::ParameterCount() const noexcept {
    return mTokenEmbeddings.ParameterCount() +
           mPositionalEmbeddings.ParameterCount() +
           mTransformerStack.ParameterCount() +
           mFinalNormalization.ParameterCount() +
           mOutputProjection.ParameterCount();
}

std::vector<const Tensor*> AlaitakeModel::ParameterTensors() const {
    std::vector<const Tensor*> tensors;
    AppendPointerRange(tensors, mTokenEmbeddings.ParameterTensors());
    AppendPointerRange(tensors,
                       mPositionalEmbeddings.ParameterTensors());
    AppendPointerRange(tensors, mTransformerStack.ParameterTensors());
    AppendPointerRange(tensors,
                       mFinalNormalization.ParameterTensors());
    AppendPointerRange(tensors, mOutputProjection.ParameterTensors());
    return tensors;
}

std::vector<Tensor*> AlaitakeModel::MutableParameterTensors() {
    std::vector<Tensor*> tensors;
    AppendMutablePointerRange(
        tensors, mTokenEmbeddings.MutableParameterTensors());
    AppendMutablePointerRange(
        tensors, mPositionalEmbeddings.MutableParameterTensors());
    AppendMutablePointerRange(
        tensors, mTransformerStack.MutableParameterTensors());
    AppendMutablePointerRange(
        tensors, mFinalNormalization.MutableParameterTensors());
    AppendMutablePointerRange(
        tensors, mOutputProjection.MutableParameterTensors());
    return tensors;
}

}  // namespace alaitake
