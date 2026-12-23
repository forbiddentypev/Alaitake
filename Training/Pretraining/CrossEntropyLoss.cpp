#include "Training/Pretraining/CrossEntropyLoss.h"

#include "Core/Numerical/TensorShape.h"
#include "Training/Gradients/GraphInternal.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <utility>

namespace alaitake {
namespace {

std::int64_t ReadTargetId(const Tensor& targets, std::size_t index) noexcept {
    if (targets.IsTyped<std::int32_t>()) {
        return targets.Data<std::int32_t>()[index];
    }
    return targets.Data<std::int64_t>()[index];
}

Status ValidateTargets(const Tensor& targets,
                       std::size_t batchSize,
                       std::size_t sequenceLength,
                       std::size_t vocabularySize,
                       std::optional<std::int64_t> ignoredTarget,
                       std::size_t& validCount) {
    if (!targets.IsTyped<std::int32_t>() &&
        !targets.IsTyped<std::int64_t>()) {
        return Status::Failure(
            ErrorCode::NotSupported,
            "Cross-entropy targets must be an Int32 or Int64 tensor");
    }
    if (targets.Shape().Rank() != 2U ||
        targets.Shape().Dimension(0) != batchSize ||
        targets.Shape().Dimension(1) != sequenceLength) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Cross-entropy targets must have shape {batch, sequence}");
    }
    const std::size_t tokenCount = batchSize * sequenceLength;
    for (std::size_t index = 0; index < tokenCount; ++index) {
        const std::int64_t id = ReadTargetId(targets, index);
        if (ignoredTarget && id == *ignoredTarget) continue;
        if (id < 0 || static_cast<std::uint64_t>(id) >= vocabularySize) {
            return Status::Failure(
                ErrorCode::OutOfRange,
                "Cross-entropy target token ID is outside the vocabulary");
        }
        ++validCount;
    }
    if (validCount == 0U) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Cross-entropy requires an active target");
    }
    return Status::Ok();
}

template <typename T>
Result<Tensor> CrossEntropyForwardTyped(const Tensor& logits,
                                        const Tensor& targets,
                                        std::size_t batchSize,
                                        std::size_t sequenceLength,
                                        std::size_t vocabularySize,
                                        std::optional<std::int64_t> ignoredTarget,
                                        std::size_t validCount) {
    Result<TensorShape> scalarShape =
        TensorShape::Create(std::initializer_list<std::size_t>{});
    if (!scalarShape) {
        return Result<Tensor>::Failure(scalarShape.Error());
    }
    Result<Tensor> outputResult =
        Tensor::Zeros(logits.Type(), scalarShape.Value());
    if (!outputResult) {
        return Result<Tensor>::Failure(outputResult.Error());
    }
    Tensor output = std::move(outputResult).Value();
    const T* logitsData = logits.Data<T>();
    const std::size_t tokenCount = batchSize * sequenceLength;
    double totalLoss = 0.0;
    for (std::size_t token = 0; token < tokenCount; ++token) {
        const std::int64_t id = ReadTargetId(targets, token);
        if (ignoredTarget && id == *ignoredTarget) continue;
        const T* row = logitsData + token * vocabularySize;
        double maximum = static_cast<double>(row[0]);
        for (std::size_t tokenId = 1; tokenId < vocabularySize; ++tokenId) {
            const double value = static_cast<double>(row[tokenId]);
            if (value > maximum) {
                maximum = value;
            }
        }
        double exponentialSum = 0.0;
        for (std::size_t tokenId = 0; tokenId < vocabularySize; ++tokenId) {
            exponentialSum +=
                std::exp(static_cast<double>(row[tokenId]) - maximum);
        }
        const std::size_t target = static_cast<std::size_t>(id);
        totalLoss += (maximum + std::log(exponentialSum)) -
                     static_cast<double>(row[target]);
    }
    output.Data<T>()[0] = static_cast<T>(
        totalLoss / static_cast<double>(validCount));
    return Result<Tensor>::Success(std::move(output));
}

template <typename T>
Status CrossEntropyBackwardTyped(const Tensor& gradient,
                                 const Tensor& logits,
                                 const Tensor& targets,
                                 std::size_t batchSize,
                                 std::size_t sequenceLength,
                                 std::size_t vocabularySize,
                                 std::optional<std::int64_t> ignoredTarget,
                                 std::size_t validCount,
                                 GraphNode* logitsNode,
                                 GradientMap& gradients) {
    Result<Tensor> logitsGradientResult =
        Tensor::Zeros(logits.Type(), logits.Shape());
    if (!logitsGradientResult) {
        return logitsGradientResult.Error();
    }
    Tensor logitsGradient = std::move(logitsGradientResult).Value();
    const double upstream = static_cast<double>(gradient.Data<T>()[0]);
    const T* logitsData = logits.Data<T>();
    T* gradientData = logitsGradient.Data<T>();
    const std::size_t tokenCount = batchSize * sequenceLength;
    const double inverseTokenCount = 1.0 / static_cast<double>(validCount);

    for (std::size_t token = 0; token < tokenCount; ++token) {
        const std::int64_t id = ReadTargetId(targets, token);
        if (ignoredTarget && id == *ignoredTarget) continue;
        const T* row = logitsData + token * vocabularySize;
        T* rowGradient = gradientData + token * vocabularySize;
        double maximum = static_cast<double>(row[0]);
        for (std::size_t tokenId = 1; tokenId < vocabularySize; ++tokenId) {
            const double value = static_cast<double>(row[tokenId]);
            if (value > maximum) {
                maximum = value;
            }
        }
        double exponentialSum = 0.0;
        for (std::size_t tokenId = 0; tokenId < vocabularySize; ++tokenId) {
            exponentialSum +=
                std::exp(static_cast<double>(row[tokenId]) - maximum);
        }
        const std::size_t target = static_cast<std::size_t>(id);
        for (std::size_t tokenId = 0; tokenId < vocabularySize; ++tokenId) {
            const double probability =
                std::exp(static_cast<double>(row[tokenId]) - maximum) /
                exponentialSum;
            const double indicator = tokenId == target ? 1.0 : 0.0;
            rowGradient[tokenId] = static_cast<T>(
                upstream * inverseTokenCount * (probability - indicator));
        }
    }
    return AccumulateGraphGradient(gradients, logitsNode,
                                   std::move(logitsGradient));
}

}  // namespace

Result<Variable> CrossEntropyLoss(const Variable& logits,
                                  const Tensor& targets,
                                  std::optional<std::int64_t> ignoredTarget) {
    GraphNode* logitsNode = AutodiffAccess::Node(logits);
    const Tensor& logitsValue = logitsNode->Value();
    if (!IsFloatingDataType(logitsValue.Type())) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Cross-entropy logits must be a Float32 or Float64 tensor"));
    }
    if (logitsValue.Shape().Rank() != 3U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Cross-entropy logits must have shape {batch, sequence, vocabulary}"));
    }
    const std::size_t batchSize = logitsValue.Shape().Dimension(0);
    const std::size_t sequenceLength = logitsValue.Shape().Dimension(1);
    const std::size_t vocabularySize = logitsValue.Shape().Dimension(2);
    if (batchSize == 0U || sequenceLength == 0U ||
        vocabularySize == 0U) {
        return Result<Variable>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Cross-entropy logits dimensions must be greater than zero"));
    }
    std::size_t validCount = 0U;
    const Status targetStatus = ValidateTargets(
        targets, batchSize, sequenceLength, vocabularySize, ignoredTarget, validCount);
    if (!targetStatus) {
        return Result<Variable>::Failure(targetStatus);
    }

    Result<Tensor> valueResult =
        logitsValue.Type() == DataType::Float32
            ? CrossEntropyForwardTyped<float>(
                  logitsValue, targets, batchSize, sequenceLength,
                  vocabularySize, ignoredTarget, validCount)
            : CrossEntropyForwardTyped<double>(
                  logitsValue, targets, batchSize, sequenceLength,
                  vocabularySize, ignoredTarget, validCount);
    if (!valueResult) {
        return Result<Variable>::Failure(valueResult.Error());
    }

    std::shared_ptr<GraphNode> logitsShared =
        AutodiffAccess::SharedNode(logits);
    Tensor targetsCopy = targets;
    BackwardFunction backward =
        [logitsShared, targetsCopy, batchSize, sequenceLength,
         vocabularySize, ignoredTarget, validCount](const Tensor& gradient,
                         GradientMap& gradients) -> Status {
        if (gradient.IsTyped<float>()) {
            return CrossEntropyBackwardTyped<float>(
                gradient, logitsShared->Value(), targetsCopy, batchSize,
                sequenceLength, vocabularySize, ignoredTarget, validCount, logitsShared.get(),
                gradients);
        }
        if (gradient.IsTyped<double>()) {
            return CrossEntropyBackwardTyped<double>(
                gradient, logitsShared->Value(), targetsCopy, batchSize,
                sequenceLength, vocabularySize, ignoredTarget, validCount, logitsShared.get(),
                gradients);
        }
        return Status::Failure(
            ErrorCode::NotSupported,
            "Cross-entropy gradients require Float32 or Float64 tensors");
    };
    return MakeOperation(std::move(valueResult).Value(), {logitsShared},
                         std::move(backward));
}

}  // namespace alaitake
