#include "Training/InstructionTuning/InstructionTrainer.h"

#include "Training/Gradients/GradientClipping.h"
#include "Training/Pretraining/CrossEntropyLoss.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

Status Invalid(std::string message) {
    return Status::Failure(ErrorCode::InvalidArgument, std::move(message));
}

double Scalar(const Tensor& tensor) {
    return tensor.IsTyped<float>() ? static_cast<double>(tensor.Data<float>()[0])
                                   : tensor.Data<double>()[0];
}

double Logit(const Tensor& tensor, std::size_t index) {
    return tensor.IsTyped<float>() ? static_cast<double>(tensor.Data<float>()[index])
                                   : tensor.Data<double>()[index];
}

// A specified Fisher-Yates permutation keeps ordering independent of the
// standard library's shuffle implementation.
std::vector<std::size_t> Order(std::size_t size, std::uint64_t seed) {
    std::vector<std::size_t> order(size);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::mt19937_64 random(seed);
    for (std::size_t i = size; i > 1; --i)
        std::swap(order[i - 1U], order[static_cast<std::size_t>(random() % i)]);
    return order;
}

}  // namespace

Result<InstructionEvaluation> EvaluateInstructions(
    const AlaitakeModel& model, const InstructionDataset& dataset,
    std::size_t batchSize) {
    if (batchSize == 0 || dataset.Size() == 0)
        return Result<InstructionEvaluation>::Failure(Invalid("Invalid evaluation batch size or dataset"));
    double loss = 0;
    std::size_t count = 0;
    std::size_t correct = 0;
    for (std::size_t start = 0; start < dataset.Size();) {
        const auto size = std::min(batchSize, dataset.Size() - start);
        std::vector<std::size_t> indices(size);
        std::iota(indices.begin(), indices.end(), start);
        auto batch = dataset.Batch(indices);
        if (!batch) return Result<InstructionEvaluation>::Failure(batch.Error());
        auto logits = model.Forward(batch.Value().tokens.inputs);
        if (!logits) return Result<InstructionEvaluation>::Failure(logits.Error());
        auto constant = CreateConstant(logits.Value().Values());
        if (!constant) return Result<InstructionEvaluation>::Failure(constant.Error());
        auto objective = CrossEntropyLoss(constant.Value(), batch.Value().tokens.targets,
                                          IgnoredInstructionTarget);
        if (!objective) return Result<InstructionEvaluation>::Failure(objective.Error());
        const double value = Scalar(objective.Value().Value());
        if (!std::isfinite(value)) return Result<InstructionEvaluation>::Failure(
            Status::Failure(ErrorCode::InternalError, "Non-finite instruction loss"));
        loss += value * static_cast<double>(batch.Value().activeTargets);
        count += batch.Value().activeTargets;
        const auto& values = logits.Value().Values();
        const auto* targets = batch.Value().tokens.targets.Data<std::int32_t>();
        const auto vocabulary = model.Configuration().vocabularySize;
        for (std::size_t row = 0; row < batch.Value().tokens.targets.NumElements(); ++row) {
            if (targets[row] == IgnoredInstructionTarget) continue;
            std::size_t best = 0;
            for (std::size_t token = 1; token < vocabulary; ++token)
                if (Logit(values, row * vocabulary + token) >
                    Logit(values, row * vocabulary + best)) best = token;
            if (best == static_cast<std::size_t>(targets[row])) ++correct;
        }
        start += size;
    }
    if (count == 0) return Result<InstructionEvaluation>::Failure(Invalid("No active targets"));
    return Result<InstructionEvaluation>::Success({
        loss / static_cast<double>(count),
        static_cast<double>(correct) / static_cast<double>(count), count});
}

Result<InstructionTrainingResult> TrainInstructions(
    AlaitakeModel& model, const InstructionDataset& dataset,
    const TrainingConfig& config, std::size_t batchSize, std::uint64_t shuffleSeed,
    const TrainingObserver& observer) {
    const auto validation = config.Validate();
    if (!validation) return Result<InstructionTrainingResult>::Failure(validation);
    if (batchSize == 0 || dataset.Size() == 0)
        return Result<InstructionTrainingResult>::Failure(Invalid("Invalid training batch size or dataset"));
    auto adapter = DifferentiableModel::Create(model);
    if (!adapter) return Result<InstructionTrainingResult>::Failure(adapter.Error());
    auto optimizerResult = AdamWOptimizer::Create(adapter.Value().Parameters(), config.optimizer);
    if (!optimizerResult) return Result<InstructionTrainingResult>::Failure(optimizerResult.Error());
    auto optimizer = std::move(optimizerResult).Value();
    auto scheduler = LearningRateScheduler::Create(config.schedule);
    if (!scheduler) return Result<InstructionTrainingResult>::Failure(scheduler.Error());
    const auto batches = dataset.Size() / batchSize + (dataset.Size() % batchSize != 0 ? 1U : 0U);
    std::vector<std::size_t> order;
    double lastLoss = 0;
    for (std::size_t step = 0; step < config.totalSteps; ++step) {
        const auto epoch = step / batches;
        const auto batchIndex = step % batches;
        if (batchIndex == 0) order = Order(dataset.Size(), shuffleSeed + epoch);
        const auto start = batchIndex * batchSize;
        const auto size = std::min(batchSize, dataset.Size() - start);
        std::vector<std::size_t> indices(order.begin() + static_cast<std::ptrdiff_t>(start),
                                         order.begin() + static_cast<std::ptrdiff_t>(start + size));
        auto batch = dataset.Batch(indices);
        if (!batch) return Result<InstructionTrainingResult>::Failure(batch.Error());
        optimizer.ZeroGradients();
        const double rate = scheduler.Value().LearningRateAt(step);
        auto status = optimizer.SetLearningRate(rate);
        if (!status) return Result<InstructionTrainingResult>::Failure(status);
        auto logits = adapter.Value().Forward(batch.Value().tokens.inputs);
        if (!logits) return Result<InstructionTrainingResult>::Failure(logits.Error());
        auto loss = CrossEntropyLoss(logits.Value(), batch.Value().tokens.targets,
                                     IgnoredInstructionTarget);
        if (!loss) return Result<InstructionTrainingResult>::Failure(loss.Error());
        lastLoss = Scalar(loss.Value().Value());
        if (!std::isfinite(lastLoss)) return Result<InstructionTrainingResult>::Failure(
            Status::Failure(ErrorCode::InternalError, "Non-finite instruction training loss"));
        status = loss.Value().Backward();
        if (!status) return Result<InstructionTrainingResult>::Failure(status);
        auto clip = ClipGradientsByGlobalNorm(adapter.Value().Parameters(), config.gradientClipNorm);
        if (!clip) return Result<InstructionTrainingResult>::Failure(clip.Error());
        if (!std::isfinite(clip.Value().totalNorm)) return Result<InstructionTrainingResult>::Failure(
            Status::Failure(ErrorCode::InternalError, "Non-finite instruction gradient norm"));
        status = optimizer.Step();
        if (!status) return Result<InstructionTrainingResult>::Failure(status);
        if (observer) observer({step + 1U, epoch, batchIndex, rate, lastLoss,
                                clip.Value().totalNorm, clip.Value().scale, clip.Value().clipped});
    }
    optimizer.ZeroGradients();
    return Result<InstructionTrainingResult>::Success(
        {optimizer.State(), config.totalSteps, lastLoss});
}

}  // namespace alaitake
