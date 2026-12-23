#include "Training/Pretraining/DifferentiableModel.h"

#include "Core/Numerical/TensorShape.h"

#include <cstddef>
#include <initializer_list>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

constexpr std::size_t kBlockParameterTensorCount = 16U;
constexpr std::size_t kFixedParameterTensorCount = 6U;

Status ExpectParameter(const Variable& parameter,
                       DataType dataType,
                       std::initializer_list<std::size_t> dimensions) {
    if (parameter.Value().Type() != dataType) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Model parameter data type does not match the model configuration");
    }
    Result<TensorShape> expectedShape =
        TensorShape::Create(dimensions);
    if (!expectedShape) {
        return expectedShape.Error();
    }
    if (!(parameter.Value().Shape() == expectedShape.Value())) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Model parameter shape does not match the model configuration");
    }
    return Status::Ok();
}

}  // namespace

Result<DifferentiableModel> DifferentiableModel::Create(
    AlaitakeModel& model) {
    const ModelConfig& config = model.Configuration();
    const std::size_t expectedTensorCount =
        kFixedParameterTensorCount +
        config.transformerLayers * kBlockParameterTensorCount;
    std::vector<Tensor*> modelTensors = model.MutableParameterTensors();
    if (modelTensors.size() != expectedTensorCount) {
        return Result<DifferentiableModel>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Model parameter tensor count does not match its configuration"));
    }

    std::vector<Variable> parameters;
    parameters.reserve(modelTensors.size());
    for (Tensor* tensor : modelTensors) {
        if (tensor == nullptr) {
            return Result<DifferentiableModel>::Failure(Status::Failure(
                ErrorCode::InternalError,
                "Model returned a null parameter tensor"));
        }
        Result<Variable> bound = BindParameter(*tensor);
        if (!bound) {
            return Result<DifferentiableModel>::Failure(bound.Error());
        }
        parameters.push_back(std::move(bound).Value());
    }

    const std::size_t embeddingDimension = config.embeddingDimension;
    const std::size_t feedForwardDimension = config.feedForwardDimension;
    const std::size_t vocabularySize = config.vocabularySize;
    const std::size_t contextLength = config.contextLength;
    const DataType dataType = config.dataType;

    const auto expect = [&](std::size_t index,
                            std::initializer_list<std::size_t> dimensions)
        -> Status {
        if (index >= parameters.size()) {
            return Status::Failure(
                ErrorCode::InternalError,
                "Model parameter index is outside the parameter collection");
        }
        return ExpectParameter(parameters[index], dataType, dimensions);
    };

    Status status = expect(0, {vocabularySize, embeddingDimension});
    if (!status) {
        return Result<DifferentiableModel>::Failure(status);
    }
    status = expect(1, {contextLength, embeddingDimension});
    if (!status) {
        return Result<DifferentiableModel>::Failure(status);
    }

    for (std::size_t layer = 0; layer < config.transformerLayers; ++layer) {
        const std::size_t base =
            2U + layer * kBlockParameterTensorCount;
        const DataType layerType = dataType;
        const Status checks[] = {
            ExpectParameter(parameters[base + 0U], layerType,
                            {embeddingDimension}),
            ExpectParameter(parameters[base + 1U], layerType,
                            {embeddingDimension}),
            ExpectParameter(parameters[base + 2U], layerType,
                            {embeddingDimension, embeddingDimension}),
            ExpectParameter(parameters[base + 3U], layerType,
                            {embeddingDimension}),
            ExpectParameter(parameters[base + 4U], layerType,
                            {embeddingDimension, embeddingDimension}),
            ExpectParameter(parameters[base + 5U], layerType,
                            {embeddingDimension}),
            ExpectParameter(parameters[base + 6U], layerType,
                            {embeddingDimension, embeddingDimension}),
            ExpectParameter(parameters[base + 7U], layerType,
                            {embeddingDimension}),
            ExpectParameter(parameters[base + 8U], layerType,
                            {embeddingDimension, embeddingDimension}),
            ExpectParameter(parameters[base + 9U], layerType,
                            {embeddingDimension}),
            ExpectParameter(parameters[base + 10U], layerType,
                            {embeddingDimension}),
            ExpectParameter(parameters[base + 11U], layerType,
                            {embeddingDimension}),
            ExpectParameter(parameters[base + 12U], layerType,
                            {embeddingDimension, feedForwardDimension}),
            ExpectParameter(parameters[base + 13U], layerType,
                            {feedForwardDimension}),
            ExpectParameter(parameters[base + 14U], layerType,
                            {feedForwardDimension, embeddingDimension}),
            ExpectParameter(parameters[base + 15U], layerType,
                            {embeddingDimension}),
        };
        for (const Status& check : checks) {
            if (!check) {
                return Result<DifferentiableModel>::Failure(check);
            }
        }
    }

    const std::size_t finalBase =
        2U + config.transformerLayers * kBlockParameterTensorCount;
    status = expect(finalBase + 0U, {embeddingDimension});
    if (!status) {
        return Result<DifferentiableModel>::Failure(status);
    }
    status = expect(finalBase + 1U, {embeddingDimension});
    if (!status) {
        return Result<DifferentiableModel>::Failure(status);
    }
    status = expect(finalBase + 2U,
                    {embeddingDimension, vocabularySize});
    if (!status) {
        return Result<DifferentiableModel>::Failure(status);
    }
    status = expect(finalBase + 3U, {vocabularySize});
    if (!status) {
        return Result<DifferentiableModel>::Failure(status);
    }

    return Result<DifferentiableModel>::Success(
        DifferentiableModel(&model, std::move(parameters)));
}

Result<Variable> DifferentiableModel::Forward(
    const Tensor& tokenIds) const {
    if (!tokenIds.IsTyped<std::int32_t>() &&
        !tokenIds.IsTyped<std::int64_t>()) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Differentiable model token IDs must be Int32 or Int64"));
    }
    if (tokenIds.Shape().Rank() != 2U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Differentiable model token IDs must have shape {batch, sequence}"));
    }
    if (tokenIds.Shape().Dimension(0) == 0U ||
        tokenIds.Shape().Dimension(1) == 0U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Differentiable model token batches and sequences must not be empty"));
    }
    const ModelConfig& config = mModel->Configuration();
    if (tokenIds.Shape().Dimension(1) > config.contextLength) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Differentiable model input sequence exceeds the context length"));
    }

    Result<Variable> tokenEmbeddings =
        EmbeddingLookup(mParameters[0], tokenIds);
    if (!tokenEmbeddings) {
        return Result<Variable>::Failure(tokenEmbeddings.Error());
    }
    Result<Variable> hidden =
        AddPositional(tokenEmbeddings.Value(), mParameters[1]);
    if (!hidden) {
        return Result<Variable>::Failure(hidden.Error());
    }

    for (std::size_t layer = 0; layer < config.transformerLayers; ++layer) {
        const std::size_t base =
            2U + layer * kBlockParameterTensorCount;
        Result<Variable> attentionInput = LayerNorm(
            hidden.Value(), mParameters[base + 0U],
            mParameters[base + 1U], config.layerNormEpsilon);
        if (!attentionInput) {
            return Result<Variable>::Failure(attentionInput.Error());
        }
        Result<Variable> query = Linear(
            attentionInput.Value(), mParameters[base + 2U],
            mParameters[base + 3U]);
        if (!query) {
            return Result<Variable>::Failure(query.Error());
        }
        Result<Variable> key = Linear(
            attentionInput.Value(), mParameters[base + 4U],
            mParameters[base + 5U]);
        if (!key) {
            return Result<Variable>::Failure(key.Error());
        }
        Result<Variable> value = Linear(
            attentionInput.Value(), mParameters[base + 6U],
            mParameters[base + 7U]);
        if (!value) {
            return Result<Variable>::Failure(value.Error());
        }
        Result<Variable> context = CausalSelfAttention(
            query.Value(), key.Value(), value.Value(),
            config.attentionHeadCount);
        if (!context) {
            return Result<Variable>::Failure(context.Error());
        }
        Result<Variable> attentionOutput = Linear(
            context.Value(), mParameters[base + 8U],
            mParameters[base + 9U]);
        if (!attentionOutput) {
            return Result<Variable>::Failure(attentionOutput.Error());
        }
        Result<Variable> attentionResidual =
            Add(hidden.Value(), attentionOutput.Value());
        if (!attentionResidual) {
            return Result<Variable>::Failure(attentionResidual.Error());
        }

        Result<Variable> feedForwardInput = LayerNorm(
            attentionResidual.Value(), mParameters[base + 10U],
            mParameters[base + 11U], config.layerNormEpsilon);
        if (!feedForwardInput) {
            return Result<Variable>::Failure(feedForwardInput.Error());
        }
        Result<Variable> feedForwardHidden = Linear(
            feedForwardInput.Value(), mParameters[base + 12U],
            mParameters[base + 13U]);
        if (!feedForwardHidden) {
            return Result<Variable>::Failure(feedForwardHidden.Error());
        }
        Result<Variable> activated =
            config.feedForwardActivation == ActivationType::Relu
                ? Relu(feedForwardHidden.Value())
                : Gelu(feedForwardHidden.Value());
        if (!activated) {
            return Result<Variable>::Failure(activated.Error());
        }
        Result<Variable> feedForwardOutput = Linear(
            activated.Value(), mParameters[base + 14U],
            mParameters[base + 15U]);
        if (!feedForwardOutput) {
            return Result<Variable>::Failure(feedForwardOutput.Error());
        }
        hidden = Add(attentionResidual.Value(), feedForwardOutput.Value());
        if (!hidden) {
            return Result<Variable>::Failure(hidden.Error());
        }
    }

    const std::size_t finalBase =
        2U + config.transformerLayers * kBlockParameterTensorCount;
    Result<Variable> normalized = LayerNorm(
        hidden.Value(), mParameters[finalBase + 0U],
        mParameters[finalBase + 1U], config.layerNormEpsilon);
    if (!normalized) {
        return Result<Variable>::Failure(normalized.Error());
    }
    return Linear(normalized.Value(), mParameters[finalBase + 2U],
                  mParameters[finalBase + 3U]);
}

const std::vector<Variable>& DifferentiableModel::Parameters() const noexcept {
    return mParameters;
}

std::size_t DifferentiableModel::ParameterTensorCount() const noexcept {
    return mParameters.size();
}

const AlaitakeModel& DifferentiableModel::Model() const noexcept {
    return *mModel;
}

AlaitakeModel& DifferentiableModel::Model() noexcept {
    return *mModel;
}

DifferentiableModel::DifferentiableModel(
    AlaitakeModel* model, std::vector<Variable> parameters)
    : mModel(model), mParameters(std::move(parameters)) {}

}  // namespace alaitake
