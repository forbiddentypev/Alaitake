#include "Runtime/Memory/RuntimeMemory.h"

#include "Core/Numerical/DataType.h"
#include "Model/Parameters/ParameterLayout.h"

#include <cstddef>
#include <limits>
#include <vector>

namespace alaitake {
namespace {

constexpr std::size_t kWorkspaceEmbeddingTensorCopies = 16U;
constexpr std::size_t kKeyValueTensorsPerLayer = 2U;

bool CheckedMultiply(std::size_t left,
                     std::size_t right,
                     std::size_t& result) noexcept {
    if (left != 0U &&
        right > std::numeric_limits<std::size_t>::max() / left) {
        return false;
    }
    result = left * right;
    return true;
}

bool CheckedAdd(std::size_t left,
                std::size_t right,
                std::size_t& result) noexcept {
    if (right > std::numeric_limits<std::size_t>::max() - left) {
        return false;
    }
    result = left + right;
    return true;
}

Result<std::size_t> ComputeParameterBytes(const ModelConfig& config) {
    const std::size_t elementSize = DataTypeSize(config.dataType);
    if (elementSize == 0U) {
        return Result<std::size_t>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Model data type has no defined element size"));
    }

    const std::vector<std::vector<std::size_t>> shapes =
        ExpectedParameterShapes(config);
    std::size_t totalBytes = 0U;
    for (const std::vector<std::size_t>& dimensions : shapes) {
        std::size_t elementCount = 1U;
        for (const std::size_t dimension : dimensions) {
            if (!CheckedMultiply(elementCount, dimension, elementCount)) {
                return Result<std::size_t>::Failure(Status::Failure(
                    ErrorCode::OutOfMemory,
                    "Model parameter size exceeds addressable memory"));
            }
        }
        std::size_t tensorBytes = 0U;
        if (!CheckedMultiply(elementCount, elementSize, tensorBytes)) {
            return Result<std::size_t>::Failure(Status::Failure(
                ErrorCode::OutOfMemory,
                "Model parameter size exceeds addressable memory"));
        }
        if (!CheckedAdd(totalBytes, tensorBytes, totalBytes)) {
            return Result<std::size_t>::Failure(Status::Failure(
                ErrorCode::OutOfMemory,
                "Model parameter size exceeds addressable memory"));
        }
    }
    return Result<std::size_t>::Success(totalBytes);
}

}  // namespace

std::size_t RuntimeMemoryPlan::TotalBytes() const noexcept {
    std::size_t total = parameterBytes;
    if (keyValueCacheBytes > std::numeric_limits<std::size_t>::max() - total) {
        return std::numeric_limits<std::size_t>::max();
    }
    total += keyValueCacheBytes;
    if (workspaceBytesEstimate >
        std::numeric_limits<std::size_t>::max() - total) {
        return std::numeric_limits<std::size_t>::max();
    }
    return total + workspaceBytesEstimate;
}

Result<RuntimeMemoryPlan> PlanInferenceMemory(const ModelConfig& config,
                                              const RuntimeLimits& limits) {
    const Status configStatus = config.Validate();
    if (!configStatus) {
        return Result<RuntimeMemoryPlan>::Failure(configStatus);
    }
    const Status limitsStatus = ValidateRuntimeLimits(limits);
    if (!limitsStatus) {
        return Result<RuntimeMemoryPlan>::Failure(limitsStatus);
    }

    const std::size_t elementSize = DataTypeSize(config.dataType);
    if (elementSize == 0U) {
        return Result<RuntimeMemoryPlan>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Model data type has no defined element size"));
    }

    Result<std::size_t> parameterBytesResult =
        ComputeParameterBytes(config);
    if (!parameterBytesResult) {
        return Result<RuntimeMemoryPlan>::Failure(
            parameterBytesResult.Error());
    }
    const std::size_t parameterBytes = parameterBytesResult.Value();

    std::size_t cacheElements = 0U;
    if (!CheckedMultiply(config.transformerLayers,
                         kKeyValueTensorsPerLayer, cacheElements) ||
        !CheckedMultiply(cacheElements, config.contextLength,
                         cacheElements) ||
        !CheckedMultiply(cacheElements, config.embeddingDimension,
                         cacheElements)) {
        return Result<RuntimeMemoryPlan>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Key/value cache size exceeds addressable memory"));
    }
    std::size_t keyValueCacheBytes = 0U;
    if (!CheckedMultiply(cacheElements, elementSize,
                         keyValueCacheBytes)) {
        return Result<RuntimeMemoryPlan>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Key/value cache size exceeds addressable memory"));
    }

    std::size_t embeddingWorkspaceElements = 0U;
    if (!CheckedMultiply(kWorkspaceEmbeddingTensorCopies,
                         config.embeddingDimension,
                         embeddingWorkspaceElements) ||
        !CheckedAdd(embeddingWorkspaceElements,
                    config.feedForwardDimension,
                    embeddingWorkspaceElements) ||
        !CheckedAdd(embeddingWorkspaceElements, config.vocabularySize,
                    embeddingWorkspaceElements) ||
        !CheckedMultiply(embeddingWorkspaceElements, config.contextLength,
                         embeddingWorkspaceElements)) {
        return Result<RuntimeMemoryPlan>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Inference workspace estimate exceeds addressable memory"));
    }
    std::size_t workspaceBytes = 0U;
    if (!CheckedMultiply(embeddingWorkspaceElements, elementSize,
                         workspaceBytes)) {
        return Result<RuntimeMemoryPlan>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Inference workspace estimate exceeds addressable memory"));
    }
    // Attention softmax and output projection each use double workspaces.
    std::size_t attentionWeightBytes = 0U;
    std::size_t projectionBytes = 0U;
    if (!CheckedMultiply(config.contextLength, sizeof(double),
                         attentionWeightBytes) ||
        !CheckedMultiply(config.vocabularySize, sizeof(double), projectionBytes) ||
        !CheckedAdd(workspaceBytes, attentionWeightBytes, workspaceBytes) ||
        !CheckedAdd(workspaceBytes, projectionBytes, workspaceBytes)) {
        return Result<RuntimeMemoryPlan>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Inference workspace estimate exceeds addressable memory"));
    }

    RuntimeMemoryPlan plan;
    plan.parameterBytes = parameterBytes;
    plan.keyValueCacheBytes = keyValueCacheBytes;
    plan.workspaceBytesEstimate = workspaceBytes;
    if (plan.TotalBytes() > limits.maximumMemoryBytes) {
        return Result<RuntimeMemoryPlan>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Inference memory plan exceeds the configured memory limit"));
    }
    return Result<RuntimeMemoryPlan>::Success(plan);
}

}  // namespace alaitake
