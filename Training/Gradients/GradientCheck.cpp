#include "Training/Gradients/GradientCheck.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

double ReadFloatingElement(const Tensor& tensor, std::size_t index) {
    if (tensor.IsTyped<float>()) {
        return static_cast<double>(tensor.Data<float>()[index]);
    }
    return tensor.Data<double>()[index];
}

void WriteFloatingElement(Tensor& tensor, std::size_t index, double value) {
    if (tensor.IsTyped<float>()) {
        tensor.Data<float>()[index] = static_cast<float>(value);
    } else {
        tensor.Data<double>()[index] = value;
    }
}

Result<std::vector<Variable>> CloneParameters(
    const std::vector<Variable>& parameters) {
    std::vector<Variable> clones;
    clones.reserve(parameters.size());
    for (const Variable& parameter : parameters) {
        if (!parameter.RequiresGradient()) {
            return Result<std::vector<Variable>>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Gradient check parameters must require gradients"));
        }
        if (!IsFloatingDataType(parameter.Value().Type())) {
            return Result<std::vector<Variable>>::Failure(Status::Failure(
                ErrorCode::NotSupported,
                "Gradient check requires Float32 or Float64 parameters"));
        }
        Result<Variable> clone = CreateParameter(parameter.Value());
        if (!clone) {
            return Result<std::vector<Variable>>::Failure(clone.Error());
        }
        clones.push_back(std::move(clone).Value());
    }
    return Result<std::vector<Variable>>::Success(std::move(clones));
}

Result<std::vector<Variable>> MakePerturbedParameters(
    const std::vector<Variable>& original,
    std::size_t targetParameter,
    std::size_t targetElement,
    double delta) {
    std::vector<Variable> clones;
    clones.reserve(original.size());
    for (std::size_t index = 0; index < original.size(); ++index) {
        Tensor value = original[index].Value();
        if (index == targetParameter) {
            const double baseValue = ReadFloatingElement(value, targetElement);
            WriteFloatingElement(value, targetElement, baseValue + delta);
        }
        Result<Variable> parameter = CreateParameter(std::move(value));
        if (!parameter) {
            return Result<std::vector<Variable>>::Failure(parameter.Error());
        }
        clones.push_back(std::move(parameter).Value());
    }
    return Result<std::vector<Variable>>::Success(std::move(clones));
}

Result<double> EvaluateScalar(const ScalarLossFunction& function,
                              const std::vector<Variable>& parameters) {
    Result<Variable> output = function(parameters);
    if (!output) {
        return Result<double>::Failure(output.Error());
    }
    const Tensor& value = output.Value().Value();
    if (!value.Shape().IsScalar()) {
        return Result<double>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Gradient check function must return a scalar output"));
    }
    if (!IsFloatingDataType(value.Type())) {
        return Result<double>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Gradient check output must be Float32 or Float64"));
    }
    const double scalar = ReadFloatingElement(value, 0);
    if (!std::isfinite(scalar)) {
        return Result<double>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Gradient check loss must be finite"));
    }
    return Result<double>::Success(scalar);
}

}  // namespace

Result<GradientCheckReport> CheckGradients(
    const std::vector<Variable>& parameters,
    const ScalarLossFunction& function,
    const GradientCheckOptions& options) {
    if (!std::isfinite(options.epsilon) || !(options.epsilon > 0.0)) {
        return Result<GradientCheckReport>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Gradient check epsilon must be finite and positive"));
    }
    if (!std::isfinite(options.absoluteTolerance) ||
        options.absoluteTolerance < 0.0 ||
        !std::isfinite(options.relativeTolerance) ||
        options.relativeTolerance < 0.0) {
        return Result<GradientCheckReport>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Gradient check tolerances must be finite and non-negative"));
    }
    if (parameters.empty()) {
        return Result<GradientCheckReport>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Gradient check requires at least one parameter"));
    }

    Result<std::vector<Variable>> analyticParamsResult =
        CloneParameters(parameters);
    if (!analyticParamsResult) {
        return Result<GradientCheckReport>::Failure(analyticParamsResult.Error());
    }
    std::vector<Variable> analyticParameters =
        std::move(analyticParamsResult).Value();

    Result<Variable> analyticOutput = function(analyticParameters);
    if (!analyticOutput) {
        return Result<GradientCheckReport>::Failure(analyticOutput.Error());
    }
    if (!analyticOutput.Value().Value().Shape().IsScalar()) {
        return Result<GradientCheckReport>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Gradient check function must return a scalar output"));
    }
    const Tensor& analyticValue = analyticOutput.Value().Value();
    if (!IsFloatingDataType(analyticValue.Type()) ||
        !std::isfinite(ReadFloatingElement(analyticValue, 0))) {
        return Result<GradientCheckReport>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Gradient check loss must be finite and floating point"));
    }
    Status backwardStatus = analyticOutput.Value().Backward();
    if (!backwardStatus) {
        return Result<GradientCheckReport>::Failure(backwardStatus);
    }

    GradientCheckReport report;
    for (std::size_t parameterIndex = 0; parameterIndex < parameters.size();
         ++parameterIndex) {
        const std::size_t elementCount =
            parameters[parameterIndex].Value().NumElements();
        for (std::size_t elementIndex = 0; elementIndex < elementCount;
             ++elementIndex) {
            Result<std::vector<Variable>> plusResult = MakePerturbedParameters(
                parameters, parameterIndex, elementIndex, options.epsilon);
            if (!plusResult) {
                return Result<GradientCheckReport>::Failure(plusResult.Error());
            }
            Result<std::vector<Variable>> minusResult = MakePerturbedParameters(
                parameters, parameterIndex, elementIndex, -options.epsilon);
            if (!minusResult) {
                return Result<GradientCheckReport>::Failure(minusResult.Error());
            }

            const double plusValue =
                ReadFloatingElement(plusResult.Value()[parameterIndex].Value(),
                                    elementIndex);
            const double minusValue =
                ReadFloatingElement(minusResult.Value()[parameterIndex].Value(),
                                    elementIndex);
            const double actualDelta = plusValue - minusValue;
            if (!std::isfinite(actualDelta) || actualDelta == 0.0) {
                return Result<GradientCheckReport>::Failure(Status::Failure(
                    ErrorCode::InvalidArgument,
                    "Gradient check epsilon is too small for parameter precision"));
            }

            Result<double> plusLoss = EvaluateScalar(function, plusResult.Value());
            if (!plusLoss) {
                return Result<GradientCheckReport>::Failure(plusLoss.Error());
            }
            Result<double> minusLoss = EvaluateScalar(function, minusResult.Value());
            if (!minusLoss) {
                return Result<GradientCheckReport>::Failure(minusLoss.Error());
            }
            const double numericalGradient =
                (plusLoss.Value() - minusLoss.Value()) / actualDelta;

            const Variable& analyticParameter = analyticParameters[parameterIndex];
            double analyticGradient = 0.0;
            if (analyticParameter.HasGradient()) {
                const Tensor& gradient = analyticParameter.Gradient();
                if (gradient.Type() != analyticParameter.Value().Type() ||
                    !(gradient.Shape() == analyticParameter.Value().Shape())) {
                    return Result<GradientCheckReport>::Failure(Status::Failure(
                        ErrorCode::InvalidArgument,
                        "Gradient type and shape must match parameter"));
                }
                analyticGradient =
                    ReadFloatingElement(gradient, elementIndex);
            }

            const double absoluteError =
                std::fabs(analyticGradient - numericalGradient);
            if (!std::isfinite(analyticGradient) ||
                !std::isfinite(numericalGradient) || !std::isfinite(absoluteError)) {
                return Result<GradientCheckReport>::Failure(Status::Failure(
                    ErrorCode::InvalidArgument, "Gradient check gradients must be finite"));
            }
            const double scale =
                std::max(std::fabs(analyticGradient), std::fabs(numericalGradient));
            const double relativeError =
                scale > 0.0 ? absoluteError / scale : 0.0;

            report.maximumAbsoluteError =
                std::max(report.maximumAbsoluteError, absoluteError);
            report.maximumRelativeError =
                std::max(report.maximumRelativeError, relativeError);
            if (absoluteError >
                options.absoluteTolerance + options.relativeTolerance * scale) {
                report.passed = false;
            }
            ++report.checkedElementCount;
        }
    }

    return Result<GradientCheckReport>::Success(report);
}

}  // namespace alaitake
