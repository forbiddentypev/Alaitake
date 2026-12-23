#include "Training/Pretraining/Trainer.h"

#include "Model/ModelFactory.h"
#include "Training/Checkpoints/Checkpoint.h"
#include "Training/Gradients/GradientClipping.h"
#include "Training/Pretraining/CrossEntropyLoss.h"

#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

Result<double> ReadScalarValue(const Tensor& tensor) {
    if (!tensor.Shape().IsScalar()) {
        return Result<double>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Expected a scalar training loss tensor"));
    }
    if (tensor.IsTyped<float>()) {
        return Result<double>::Success(
            static_cast<double>(tensor.Data<float>()[0]));
    }
    if (tensor.IsTyped<double>()) {
        return Result<double>::Success(tensor.Data<double>()[0]);
    }
    return Result<double>::Failure(Status::Failure(
        ErrorCode::NotSupported,
        "Scalar loss tensor must use Float32 or Float64"));
}

Status CopyCheckpointParameters(AlaitakeModel& model,
                                const std::vector<Tensor>& parameters) {
    std::vector<Tensor*> modelParameters = model.MutableParameterTensors();
    if (modelParameters.size() != parameters.size()) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint parameter count does not match the model instance");
    }
    for (std::size_t index = 0; index < modelParameters.size(); ++index) {
        if (modelParameters[index] == nullptr) {
            return Status::Failure(
                ErrorCode::InternalError,
                "Model returned a null parameter tensor");
        }
        const Tensor& source = parameters[index];
        Tensor& destination = *modelParameters[index];
        if (source.Type() != destination.Type() ||
            !(source.Shape() == destination.Shape())) {
            return Status::Failure(
                ErrorCode::InvalidArgument,
                "Checkpoint parameter type and shape do not match the model instance");
        }
    }
    for (std::size_t index = 0; index < modelParameters.size(); ++index) {
        *modelParameters[index] = parameters[index];
    }
    return Status::Ok();
}

Status ValidateModelDataCompatibility(const AlaitakeModel& model,
                                      const DataPipeline& data) {
    const ModelConfig& modelConfig = model.Configuration();
    if (data.Config().sequenceLength > modelConfig.contextLength) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Data pipeline sequenceLength exceeds the model context length");
    }
    if (static_cast<std::size_t>(data.MaximumTokenId()) >=
        modelConfig.vocabularySize) {
        return Status::Failure(
            ErrorCode::OutOfRange,
            "Data pipeline token ID is outside the model vocabulary");
    }
    return Status::Ok();
}

}  // namespace

Status TrainingConfig::Validate() const {
    if (totalSteps == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Training totalSteps must be greater than zero");
    }
    if (!std::isfinite(gradientClipNorm) || !(gradientClipNorm > 0.0)) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Training gradientClipNorm must be finite and positive");
    }
    const Status optimizerStatus = ValidateAdamWConfig(optimizer);
    if (!optimizerStatus) {
        return optimizerStatus;
    }
    const Result<LearningRateScheduler> schedulerResult =
        LearningRateScheduler::Create(schedule);
    if (!schedulerResult) {
        return schedulerResult.Error();
    }
    if (!(schedulerResult.Value().LearningRateAt(0) > 0.0) ||
        !(schedulerResult.Value().LearningRateAt(totalSteps - 1U) > 0.0)) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Training schedule produces a non-positive learning rate within totalSteps");
    }
    return Status::Ok();
}

Result<Trainer> Trainer::Create(AlaitakeModel model,
                                DataPipeline data,
                                TrainingConfig config,
                                TrainingObserver observer) {
    const Status configStatus = config.Validate();
    if (!configStatus) {
        return Result<Trainer>::Failure(configStatus);
    }
    std::unique_ptr<AlaitakeModel> modelPointer =
        std::make_unique<AlaitakeModel>(std::move(model));
    const Status compatibilityStatus =
        ValidateModelDataCompatibility(*modelPointer, data);
    if (!compatibilityStatus) {
        return Result<Trainer>::Failure(compatibilityStatus);
    }
    Result<DifferentiableModel> differentiableResult =
        DifferentiableModel::Create(*modelPointer);
    if (!differentiableResult) {
        return Result<Trainer>::Failure(differentiableResult.Error());
    }
    DifferentiableModel differentiable =
        std::move(differentiableResult).Value();
    Result<AdamWOptimizer> optimizerResult = AdamWOptimizer::Create(
        differentiable.Parameters(), config.optimizer);
    if (!optimizerResult) {
        return Result<Trainer>::Failure(optimizerResult.Error());
    }
    Result<LearningRateScheduler> schedulerResult =
        LearningRateScheduler::Create(config.schedule);
    if (!schedulerResult) {
        return Result<Trainer>::Failure(schedulerResult.Error());
    }
    return Result<Trainer>::Success(Trainer(
        std::move(modelPointer), std::move(differentiable),
        std::move(data), config, std::move(schedulerResult).Value(),
        std::move(optimizerResult).Value(), std::move(observer), 0U));
}

Result<Trainer> Trainer::Resume(const std::string& checkpointPath,
                                DataPipeline data,
                                TrainingConfig config,
                                TrainingObserver observer) {
    const Status configStatus = config.Validate();
    if (!configStatus) {
        return Result<Trainer>::Failure(configStatus);
    }
    Result<Checkpoint> checkpointResult = Checkpoint::Load(checkpointPath);
    if (!checkpointResult) {
        return Result<Trainer>::Failure(checkpointResult.Error());
    }
    Checkpoint checkpoint = std::move(checkpointResult).Value();
    Result<AlaitakeModel> modelResult =
        ModelFactory::Create(checkpoint.modelConfig, 0U);
    if (!modelResult) {
        return Result<Trainer>::Failure(modelResult.Error());
    }
    AlaitakeModel model = std::move(modelResult).Value();
    const Status compatibilityStatus =
        ValidateModelDataCompatibility(model, data);
    if (!compatibilityStatus) {
        return Result<Trainer>::Failure(compatibilityStatus);
    }
    const Status copyStatus =
        CopyCheckpointParameters(model, checkpoint.parameters);
    if (!copyStatus) {
        return Result<Trainer>::Failure(copyStatus);
    }
    std::unique_ptr<AlaitakeModel> modelPointer =
        std::make_unique<AlaitakeModel>(std::move(model));
    Result<DifferentiableModel> differentiableResult =
        DifferentiableModel::Create(*modelPointer);
    if (!differentiableResult) {
        return Result<Trainer>::Failure(differentiableResult.Error());
    }
    DifferentiableModel differentiable =
        std::move(differentiableResult).Value();
    const AdamWConfig optimizerConfig =
        checkpoint.optimizerState.config;
    const Status optimizerConfigStatus =
        ValidateAdamWConfig(optimizerConfig);
    if (!optimizerConfigStatus) {
        return Result<Trainer>::Failure(optimizerConfigStatus);
    }
    Result<AdamWOptimizer> optimizerResult = AdamWOptimizer::Create(
        differentiable.Parameters(), optimizerConfig);
    if (!optimizerResult) {
        return Result<Trainer>::Failure(optimizerResult.Error());
    }
    AdamWOptimizer optimizer = std::move(optimizerResult).Value();
    const Status restoreStatus =
        optimizer.RestoreState(checkpoint.optimizerState);
    if (!restoreStatus) {
        return Result<Trainer>::Failure(restoreStatus);
    }
    Result<LearningRateScheduler> schedulerResult =
        LearningRateScheduler::Create(config.schedule);
    if (!schedulerResult) {
        return Result<Trainer>::Failure(schedulerResult.Error());
    }
    return Result<Trainer>::Success(Trainer(
        std::move(modelPointer), std::move(differentiable),
        std::move(data), config, std::move(schedulerResult).Value(),
        std::move(optimizer), std::move(observer), checkpoint.globalStep));
}

Trainer::Trainer(std::unique_ptr<AlaitakeModel> model,
                 DifferentiableModel differentiable,
                 DataPipeline data,
                 TrainingConfig config,
                 LearningRateScheduler scheduler,
                 AdamWOptimizer optimizer,
                 TrainingObserver observer,
                 std::size_t globalStep)
    : mModel(std::move(model)),
      mDifferentiable(std::move(differentiable)),
      mData(std::move(data)),
      mConfig(std::move(config)),
      mScheduler(std::move(scheduler)),
      mOptimizer(std::move(optimizer)),
      mObserver(std::move(observer)),
      mGlobalStep(globalStep) {}

Status Trainer::Train() {
    if (mData.TrainingBatchCount() == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Data pipeline has no training batches");
    }
    while (mGlobalStep < mConfig.totalSteps) {
        const std::size_t epoch =
            mGlobalStep / mData.TrainingBatchCount();
        const std::size_t batchIndex =
            mGlobalStep % mData.TrainingBatchCount();
        Result<SequenceBatch> batchResult =
            mData.TrainingBatchForStep(mGlobalStep);
        if (!batchResult) {
            return batchResult.Error();
        }
        SequenceBatch& batch = batchResult.Value();

        mOptimizer.ZeroGradients();
        const double learningRate =
            mScheduler.LearningRateAt(mGlobalStep);
        Status status = mOptimizer.SetLearningRate(learningRate);
        if (!status) {
            return status;
        }

        Result<Variable> logits =
            mDifferentiable.Forward(batch.inputs);
        if (!logits) {
            return logits.Error();
        }
        Result<Variable> loss =
            CrossEntropyLoss(logits.Value(), batch.targets);
        if (!loss) {
            return loss.Error();
        }
        Result<double> lossValue = ReadScalarValue(loss.Value().Value());
        if (!lossValue) {
            return lossValue.Error();
        }
        if (!std::isfinite(lossValue.Value())) {
            return Status::Failure(
                ErrorCode::InternalError,
                "Training loss became non-finite at step " +
                    std::to_string(mGlobalStep + 1U));
        }

        status = loss.Value().Backward();
        if (!status) {
            return status;
        }
        Result<GradientClipInfo> clipResult =
            ClipGradientsByGlobalNorm(mDifferentiable.Parameters(),
                                      mConfig.gradientClipNorm);
        if (!clipResult) {
            return clipResult.Error();
        }
        if (!std::isfinite(clipResult.Value().totalNorm)) {
            return Status::Failure(
                ErrorCode::InternalError,
                "Gradient norm became non-finite at step " +
                    std::to_string(mGlobalStep + 1U));
        }
        status = mOptimizer.Step();
        if (!status) {
            return status;
        }
        ++mGlobalStep;
        mOptimizer.ZeroGradients();

        TrainingStepMetrics metrics;
        metrics.step = mGlobalStep;
        metrics.epoch = epoch;
        metrics.batchIndex = batchIndex;
        metrics.learningRate = learningRate;
        metrics.loss = lossValue.Value();
        metrics.gradientNorm = clipResult.Value().totalNorm;
        metrics.gradientScale = clipResult.Value().scale;
        metrics.gradientClipped = clipResult.Value().clipped;
        mHistory.push_back(metrics);
        if (mObserver) {
            mObserver(metrics);
        }
    }
    return Status::Ok();
}

Status Trainer::SaveCheckpoint(const std::string& path) const {
    Checkpoint checkpoint;
    checkpoint.modelConfig = mModel->Configuration();
    const std::vector<const Tensor*> parameters =
        mModel->ParameterTensors();
    checkpoint.parameters.reserve(parameters.size());
    for (const Tensor* parameter : parameters) {
        if (parameter == nullptr) {
            return Status::Failure(
                ErrorCode::InternalError,
                "Model returned a null parameter tensor");
        }
        checkpoint.parameters.push_back(*parameter);
    }
    checkpoint.optimizerState = mOptimizer.State();
    checkpoint.globalStep = mGlobalStep;
    return checkpoint.Save(path);
}

Result<double> Trainer::EvaluateValidationLoss() const {
    if (mData.ValidationBatchCount() == 0U) {
        return Result<double>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Data pipeline has no validation batches"));
    }
    double weightedLoss = 0.0;
    std::size_t totalTokens = 0;
    for (std::size_t batchIndex = 0;
         batchIndex < mData.ValidationBatchCount(); ++batchIndex) {
        Result<SequenceBatch> batchResult =
            mData.ValidationBatch(batchIndex);
        if (!batchResult) {
            return Result<double>::Failure(batchResult.Error());
        }
        const SequenceBatch& batch = batchResult.Value();
        Result<Variable> logits =
            mDifferentiable.Forward(batch.inputs);
        if (!logits) {
            return Result<double>::Failure(logits.Error());
        }
        Result<Variable> loss =
            CrossEntropyLoss(logits.Value(), batch.targets);
        if (!loss) {
            return Result<double>::Failure(loss.Error());
        }
        Result<double> lossValue = ReadScalarValue(loss.Value().Value());
        if (!lossValue) {
            return Result<double>::Failure(lossValue.Error());
        }
        if (!std::isfinite(lossValue.Value())) {
            return Result<double>::Failure(Status::Failure(
                ErrorCode::InternalError,
                "Validation loss became non-finite"));
        }
        const TensorShape& inputShape = batch.inputs.Shape();
        const std::size_t tokenCount =
            inputShape.Dimension(0) * inputShape.Dimension(1);
        weightedLoss += lossValue.Value() *
                        static_cast<double>(tokenCount);
        totalTokens += tokenCount;
    }
    if (totalTokens == 0U) {
        return Result<double>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Validation evaluation processed no tokens"));
    }
    return Result<double>::Success(
        weightedLoss / static_cast<double>(totalTokens));
}

const AlaitakeModel& Trainer::Model() const noexcept {
    return *mModel;
}

AlaitakeModel& Trainer::Model() noexcept {
    return *mModel;
}

const DataPipeline& Trainer::Data() const noexcept {
    return mData;
}

const TrainingConfig& Trainer::Config() const noexcept {
    return mConfig;
}

const AdamWOptimizer& Trainer::Optimizer() const noexcept {
    return mOptimizer;
}

std::size_t Trainer::GlobalStep() const noexcept {
    return mGlobalStep;
}

const std::vector<TrainingStepMetrics>& Trainer::History() const noexcept {
    return mHistory;
}

}  // namespace alaitake
