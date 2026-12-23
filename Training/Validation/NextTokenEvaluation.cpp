#include "Training/Validation/NextTokenEvaluation.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace alaitake {

Result<NextTokenEvaluation> EvaluateNextTokenPrediction(
    const AlaitakeModel& model,
    const DataPipeline& data) {
    if (data.ValidationBatchCount() == 0U) {
        return Result<NextTokenEvaluation>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Data pipeline has no validation batches"));
    }

    double totalLoss = 0.0;
    std::size_t correctPredictions = 0;
    std::size_t totalTokens = 0;

    for (std::size_t batchIndex = 0;
         batchIndex < data.ValidationBatchCount(); ++batchIndex) {
        Result<SequenceBatch> batchResult = data.ValidationBatch(batchIndex);
        if (!batchResult) {
            return Result<NextTokenEvaluation>::Failure(batchResult.Error());
        }
        const SequenceBatch& batch = batchResult.Value();
        if (!batch.targets.IsTyped<std::int32_t>() ||
            !(batch.inputs.Shape() == batch.targets.Shape()) ||
            batch.targets.Shape().Rank() != 2U) {
            return Result<NextTokenEvaluation>::Failure(Status::Failure(
                ErrorCode::InternalError,
                "Validation batch has an invalid target tensor"));
        }

        Result<Logits> logitsResult = model.Forward(batch.inputs);
        if (!logitsResult) {
            return Result<NextTokenEvaluation>::Failure(logitsResult.Error());
        }
        const Logits& logits = logitsResult.Value();
        const Tensor& values = logits.Values();
        if (values.Shape().Dimension(0) != batch.inputs.Shape().Dimension(0) ||
            values.Shape().Dimension(1) != batch.inputs.Shape().Dimension(1) ||
            values.Shape().Dimension(2) == 0U) {
            return Result<NextTokenEvaluation>::Failure(Status::Failure(
                ErrorCode::InternalError,
                "Model logits do not match the validation batch shape"));
        }
        if (!values.IsTyped<float>() && !values.IsTyped<double>()) {
            return Result<NextTokenEvaluation>::Failure(Status::Failure(
                ErrorCode::InternalError,
                "Model logits must use Float32 or Float64"));
        }

        const std::size_t vocabularySize = values.Shape().Dimension(2);
        const std::size_t rowCount =
            batch.inputs.Shape().Dimension(0) *
            batch.inputs.Shape().Dimension(1);
        const std::int32_t* targets = batch.targets.Data<std::int32_t>();
        const float* floatData =
            values.IsTyped<float>() ? values.Data<float>() : nullptr;
        const double* doubleData =
            values.IsTyped<double>() ? values.Data<double>() : nullptr;

        for (std::size_t row = 0; row < rowCount; ++row) {
            const std::int32_t target = targets[row];
            if (target < 0 ||
                static_cast<std::size_t>(target) >= vocabularySize) {
                return Result<NextTokenEvaluation>::Failure(Status::Failure(
                    ErrorCode::OutOfRange,
                    "Validation target token ID is outside the model vocabulary"));
            }
            const std::size_t targetIndex =
                static_cast<std::size_t>(target);
            const std::size_t rowOffset = row * vocabularySize;

            double maximum =
                doubleData != nullptr
                    ? doubleData[rowOffset]
                    : static_cast<double>(floatData[rowOffset]);
            if (!std::isfinite(maximum)) {
                return Result<NextTokenEvaluation>::Failure(Status::Failure(
                    ErrorCode::InternalError,
                    "Validation logits contain a non-finite value"));
            }
            std::size_t prediction = 0;
            for (std::size_t vocabulary = 1; vocabulary < vocabularySize;
                 ++vocabulary) {
                const double value =
                    doubleData != nullptr
                        ? doubleData[rowOffset + vocabulary]
                        : static_cast<double>(floatData[rowOffset + vocabulary]);
                if (!std::isfinite(value)) {
                    return Result<NextTokenEvaluation>::Failure(Status::Failure(
                        ErrorCode::InternalError,
                        "Validation logits contain a non-finite value"));
                }
                if (value > maximum) {
                    maximum = value;
                    prediction = vocabulary;
                }
            }
            double exponentialSum = 0.0;
            for (std::size_t vocabulary = 0; vocabulary < vocabularySize;
                 ++vocabulary) {
                const double value =
                    doubleData != nullptr
                        ? doubleData[rowOffset + vocabulary]
                        : static_cast<double>(floatData[rowOffset + vocabulary]);
                exponentialSum += std::exp(value - maximum);
            }
            const double targetValue =
                doubleData != nullptr
                    ? doubleData[rowOffset + targetIndex]
                    : static_cast<double>(floatData[rowOffset + targetIndex]);
            totalLoss +=
                (maximum + std::log(exponentialSum)) - targetValue;
            if (prediction == targetIndex) {
                ++correctPredictions;
            }
            ++totalTokens;
        }
    }

    if (totalTokens == 0U || !std::isfinite(totalLoss)) {
        return Result<NextTokenEvaluation>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Validation evaluation produced no finite tokens"));
    }

    NextTokenEvaluation evaluation;
    evaluation.loss =
        totalLoss / static_cast<double>(totalTokens);
    evaluation.accuracy =
        static_cast<double>(correctPredictions) /
        static_cast<double>(totalTokens);
    evaluation.tokenCount = totalTokens;
    evaluation.batchCount = data.ValidationBatchCount();
    return Result<NextTokenEvaluation>::Success(evaluation);
}

}  // namespace alaitake
