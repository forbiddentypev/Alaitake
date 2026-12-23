#include "Training/Optimization/AdamW.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace alaitake {

Status ValidateAdamWConfig(const AdamWConfig& config) {
    if (!std::isfinite(config.learningRate) || !(config.learningRate > 0.0)) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "AdamW learningRate must be finite and positive");
    }
    if (!std::isfinite(config.beta1) || config.beta1 < 0.0 || config.beta1 >= 1.0) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "AdamW beta1 must be in [0, 1)");
    }
    if (!std::isfinite(config.beta2) || config.beta2 < 0.0 || config.beta2 >= 1.0) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "AdamW beta2 must be in [0, 1)");
    }
    if (!std::isfinite(config.epsilon) || !(config.epsilon > 0.0)) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "AdamW epsilon must be finite and positive");
    }
    if (!std::isfinite(config.weightDecay) || config.weightDecay < 0.0) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "AdamW weightDecay must be finite and non-negative");
    }
    return Status::Ok();
}

namespace {

template <typename T>
Status ApplyStep(Tensor& parameter,
                 const Tensor& gradient,
                 Tensor& firstMoment,
                 Tensor& secondMoment,
                 const AdamWConfig& config,
                 double biasCorrection1,
                 double biasCorrection2,
                 bool apply) {
    T* parameterData = parameter.Data<T>();
    const T* gradientData = gradient.Data<T>();
    T* firstData = firstMoment.Data<T>();
    T* secondData = secondMoment.Data<T>();
    const std::size_t count = parameter.NumElements();

    for (std::size_t index = 0; index < count; ++index) {
        const double gradientValue = static_cast<double>(gradientData[index]);
        const double parameterValue = static_cast<double>(parameterData[index]);
        const double firstMomentValue = static_cast<double>(firstData[index]);
        const double secondMomentValue = static_cast<double>(secondData[index]);
        if (!std::isfinite(gradientValue) || !std::isfinite(parameterValue) ||
            !std::isfinite(firstMomentValue) || !std::isfinite(secondMomentValue) ||
            secondMomentValue < 0.0) {
            return Status::Failure(ErrorCode::InvalidArgument,
                                   "AdamW parameters, gradients and moments must be finite");
        }
        const double firstValue =
            config.beta1 * firstMomentValue +
            (1.0 - config.beta1) * gradientValue;
        const double secondValue =
            config.beta2 * secondMomentValue +
            (1.0 - config.beta2) * gradientValue * gradientValue;
        const double correctedFirst = firstValue / biasCorrection1;
        const double correctedSecond = secondValue / biasCorrection2;
        const double adaptiveUpdate =
            correctedFirst / (std::sqrt(correctedSecond) + config.epsilon);
        const double decayed =
            parameterValue * (1.0 - config.learningRate * config.weightDecay);
        const double nextValue = decayed - config.learningRate * adaptiveUpdate;
        const double limit = static_cast<double>(std::numeric_limits<T>::max());
        if (!std::isfinite(firstValue) || !std::isfinite(secondValue) ||
            !std::isfinite(correctedFirst) || !std::isfinite(correctedSecond) ||
            !std::isfinite(nextValue) || std::abs(firstValue) > limit ||
            secondValue > limit || std::abs(nextValue) > limit) {
            return Status::Failure(ErrorCode::InvalidArgument,
                                   "AdamW update exceeds finite parameter precision");
        }
        if (apply) {
            firstData[index] = static_cast<T>(firstValue);
            secondData[index] = static_cast<T>(secondValue);
            parameterData[index] = static_cast<T>(nextValue);
        }
    }
    return Status::Ok();
}

Status ApplyStepDispatch(Tensor& parameter,
                         const Tensor& gradient,
                         Tensor& firstMoment,
                         Tensor& secondMoment,
                         const AdamWConfig& config,
                         double biasCorrection1,
                         double biasCorrection2,
                         bool apply) {
    switch (parameter.Type()) {
        case DataType::Float32:
            return ApplyStep<float>(parameter, gradient, firstMoment, secondMoment,
                                    config, biasCorrection1, biasCorrection2, apply);
        case DataType::Float64:
            return ApplyStep<double>(parameter, gradient, firstMoment, secondMoment,
                                     config, biasCorrection1, biasCorrection2, apply);
        default:
            break;
    }
    return Status::Failure(ErrorCode::NotSupported,
                           "AdamW requires Float32 or Float64 parameters");
}

}  // namespace

Result<AdamWOptimizer> AdamWOptimizer::Create(std::vector<Variable> parameters,
                                                const AdamWConfig& config) {
    const Status validation = ValidateAdamWConfig(config);
    if (!validation) {
        return Result<AdamWOptimizer>::Failure(validation);
    }
    if (parameters.empty()) {
        return Result<AdamWOptimizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "AdamW requires at least one parameter"));
    }

    std::vector<ParameterState> states;
    states.reserve(parameters.size());
    std::vector<const Tensor*> seenParameters;
    seenParameters.reserve(parameters.size());
    for (Variable& parameter : parameters) {
        if (!parameter.RequiresGradient()) {
            return Result<AdamWOptimizer>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "AdamW parameters must require gradients"));
        }
        const Tensor* parameterAddress = &parameter.Value();
        for (const Tensor* seen : seenParameters) {
            if (seen == parameterAddress) {
                return Result<AdamWOptimizer>::Failure(Status::Failure(
                    ErrorCode::InvalidArgument,
                    "AdamW parameters must be distinct"));
            }
        }
        seenParameters.push_back(parameterAddress);
        const DataType type = parameter.Value().Type();
        if (!IsFloatingDataType(type)) {
            return Result<AdamWOptimizer>::Failure(Status::Failure(
                ErrorCode::NotSupported,
                "AdamW requires Float32 or Float64 parameters"));
        }

        Result<Tensor> firstMoment =
            Tensor::Zeros(type, parameter.Value().Shape());
        if (!firstMoment) {
            return Result<AdamWOptimizer>::Failure(firstMoment.Error());
        }
        Result<Tensor> secondMoment =
            Tensor::Zeros(type, parameter.Value().Shape());
        if (!secondMoment) {
            return Result<AdamWOptimizer>::Failure(secondMoment.Error());
        }

        states.push_back(ParameterState{
            parameter,
            std::move(firstMoment).Value(),
            std::move(secondMoment).Value(),
            0,
        });
    }

    return Result<AdamWOptimizer>::Success(
        AdamWOptimizer(config, std::move(states)));
}

AdamWOptimizer::AdamWOptimizer(AdamWConfig config,
                               std::vector<ParameterState> states)
    : mConfig(config), mStates(std::move(states)) {}

Status AdamWOptimizer::SetLearningRate(double learningRate) {
    if (!std::isfinite(learningRate) || !(learningRate > 0.0)) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "AdamW learningRate must be finite and positive");
    }
    mConfig.learningRate = learningRate;
    return Status::Ok();
}

Status AdamWOptimizer::Step() {
    for (ParameterState& state : mStates) {
        const DataType type = state.Parameter.Value().Type();
        if (!IsFloatingDataType(type)) {
            return Status::Failure(
                ErrorCode::NotSupported,
                "AdamW requires Float32 or Float64 parameters");
        }
        if (state.FirstMoment.Type() != type || state.SecondMoment.Type() != type ||
            !(state.FirstMoment.Shape() == state.Parameter.Value().Shape()) ||
            !(state.SecondMoment.Shape() == state.Parameter.Value().Shape())) {
            return Status::Failure(
                ErrorCode::InvalidArgument,
                "AdamW state does not match parameter type and shape");
        }
        if (state.Parameter.HasGradient()) {
            const Tensor& gradient = state.Parameter.Gradient();
            if (gradient.Type() != type ||
                !(gradient.Shape() == state.Parameter.Value().Shape())) {
                return Status::Failure(
                    ErrorCode::InvalidArgument,
                    "AdamW gradient does not match parameter type and shape");
            }
            if (state.StepCount == std::numeric_limits<std::size_t>::max() ||
                mStepCount == std::numeric_limits<std::size_t>::max()) {
                return Status::Failure(ErrorCode::InvalidArgument, "AdamW step count overflow");
            }
            const double step = static_cast<double>(state.StepCount + 1U);
            const double correction1 = 1.0 - std::pow(mConfig.beta1, step);
            const double correction2 = 1.0 - std::pow(mConfig.beta2, step);
            // Validate every tensor before changing any parameter or moment.
            const Status status = ApplyStepDispatch(
                state.Parameter.MutableValue(), gradient, state.FirstMoment,
                state.SecondMoment, mConfig, correction1, correction2, false);
            if (!status) return status;
        }
    }

    bool updatedAny = false;
    for (ParameterState& state : mStates) {
        if (!state.Parameter.HasGradient()) {
            continue;
        }
        const std::size_t nextStep = state.StepCount + 1;
        const double biasCorrection1 =
            1.0 - std::pow(mConfig.beta1, static_cast<double>(nextStep));
        const double biasCorrection2 =
            1.0 - std::pow(mConfig.beta2, static_cast<double>(nextStep));
        Status status = ApplyStepDispatch(
            state.Parameter.MutableValue(), state.Parameter.Gradient(),
            state.FirstMoment, state.SecondMoment, mConfig, biasCorrection1,
            biasCorrection2, true);
        if (!status) {
            return status;
        }
        state.StepCount = nextStep;
        updatedAny = true;
    }

    if (updatedAny) {
        ++mStepCount;
    }
    return Status::Ok();
}

void AdamWOptimizer::ZeroGradients() {
    for (ParameterState& state : mStates) {
        state.Parameter.ZeroGradient();
    }
}

AdamWState AdamWOptimizer::State() const {
    AdamWState state;
    state.config = mConfig;
    state.stepCount = mStepCount;
    state.firstMoments.reserve(mStates.size());
    state.secondMoments.reserve(mStates.size());
    state.parameterStepCounts.reserve(mStates.size());
    for (const ParameterState& parameterState : mStates) {
        state.firstMoments.push_back(parameterState.FirstMoment);
        state.secondMoments.push_back(parameterState.SecondMoment);
        state.parameterStepCounts.push_back(parameterState.StepCount);
    }
    return state;
}

Status AdamWOptimizer::RestoreState(const AdamWState& state) {
    const Status configStatus = ValidateAdamWConfig(state.config);
    if (!configStatus) {
        return configStatus;
    }
    if (state.firstMoments.size() != mStates.size() ||
        state.secondMoments.size() != mStates.size() ||
        state.parameterStepCounts.size() != mStates.size()) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "AdamW state does not match the optimizer parameter count");
    }

    for (std::size_t index = 0; index < mStates.size(); ++index) {
        const Tensor& parameterValue = mStates[index].Parameter.Value();
        const Tensor& firstMoment = state.firstMoments[index];
        const Tensor& secondMoment = state.secondMoments[index];
        if (firstMoment.Type() != parameterValue.Type() ||
            secondMoment.Type() != parameterValue.Type() ||
            !(firstMoment.Shape() == parameterValue.Shape()) ||
            !(secondMoment.Shape() == parameterValue.Shape())) {
            return Status::Failure(
                ErrorCode::InvalidArgument,
                "AdamW state tensor type and shape must match parameters");
        }
        if (!IsFloatingDataType(firstMoment.Type())) {
            return Status::Failure(
                ErrorCode::NotSupported,
                "AdamW state requires Float32 or Float64 tensors");
        }
        const std::size_t count = firstMoment.NumElements();
        if (firstMoment.IsTyped<float>()) {
            const float* firstData = firstMoment.Data<float>();
            const float* secondData = secondMoment.Data<float>();
            for (std::size_t element = 0; element < count; ++element) {
                if (!std::isfinite(firstData[element]) ||
                    !std::isfinite(secondData[element]) ||
                    secondData[element] < 0.0F) {
                    return Status::Failure(
                        ErrorCode::InvalidArgument,
                        "AdamW moment tensors must be finite and non-negative");
                }
            }
        } else {
            const double* firstData = firstMoment.Data<double>();
            const double* secondData = secondMoment.Data<double>();
            for (std::size_t element = 0; element < count; ++element) {
                if (!std::isfinite(firstData[element]) ||
                    !std::isfinite(secondData[element]) ||
                    secondData[element] < 0.0) {
                    return Status::Failure(
                        ErrorCode::InvalidArgument,
                        "AdamW moment tensors must be finite and non-negative");
                }
            }
        }
    }

    mConfig = state.config;
    mStepCount = state.stepCount;
    for (std::size_t index = 0; index < mStates.size(); ++index) {
        mStates[index].FirstMoment = state.firstMoments[index];
        mStates[index].SecondMoment = state.secondMoments[index];
        mStates[index].StepCount = state.parameterStepCounts[index];
    }
    return Status::Ok();
}

const AdamWConfig& AdamWOptimizer::Config() const noexcept {
    return mConfig;
}

std::size_t AdamWOptimizer::StepCount() const noexcept {
    return mStepCount;
}

}  // namespace alaitake
