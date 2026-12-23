#include "Training/Gradients/GradientClipping.h"

#include <cmath>
#include <cstddef>

namespace alaitake {
namespace {

template <typename T>
void AddSquaredNorm(const Tensor& gradient, double& sumSquares) {
    const T* data = gradient.Data<T>();
    const std::size_t count = gradient.NumElements();
    for (std::size_t index = 0; index < count; ++index) {
        const double value = static_cast<double>(data[index]);
        sumSquares += value * value;
    }
}

template <typename T>
void ScaleTensorInPlace(Tensor& tensor, double scale) {
    T* data = tensor.Data<T>();
    const std::size_t count = tensor.NumElements();
    for (std::size_t index = 0; index < count; ++index) {
        data[index] = static_cast<T>(static_cast<double>(data[index]) * scale);
    }
}

}  // namespace

Result<GradientClipInfo> ClipGradientsByGlobalNorm(
    const std::vector<Variable>& parameters, double maxNorm) {
    if (!std::isfinite(maxNorm) || !(maxNorm > 0.0)) {
        return Result<GradientClipInfo>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Gradient clipping maxNorm must be finite and positive"));
    }

    double sumSquares = 0.0;
    for (const Variable& parameter : parameters) {
        if (!parameter.HasGradient()) {
            continue;
        }
        const Tensor& value = parameter.Value();
        const Tensor& gradient = parameter.Gradient();
        if (gradient.Type() != value.Type() ||
            !(gradient.Shape() == value.Shape())) {
            return Result<GradientClipInfo>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Gradient does not match parameter type and shape"));
        }
        if (gradient.IsTyped<float>()) {
            AddSquaredNorm<float>(gradient, sumSquares);
        } else if (gradient.IsTyped<double>()) {
            AddSquaredNorm<double>(gradient, sumSquares);
        } else {
            return Result<GradientClipInfo>::Failure(Status::Failure(
                ErrorCode::NotSupported,
                "Gradient clipping requires Float32 or Float64 gradients"));
        }
    }

    GradientClipInfo info;
    info.totalNorm = std::sqrt(sumSquares);
    if (!std::isfinite(info.totalNorm)) {
        return Result<GradientClipInfo>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Gradient norm must be finite"));
    }
    if (sumSquares == 0.0 || info.totalNorm <= maxNorm) {
        return Result<GradientClipInfo>::Success(info);
    }

    info.scale = maxNorm / info.totalNorm;
    info.clipped = true;
    for (const Variable& parameter : parameters) {
        Tensor* gradient = parameter.MutableGradient();
        if (gradient == nullptr) {
            continue;
        }
        if (gradient->IsTyped<float>()) {
            ScaleTensorInPlace<float>(*gradient, info.scale);
        } else {
            ScaleTensorInPlace<double>(*gradient, info.scale);
        }
    }
    return Result<GradientClipInfo>::Success(info);
}

}  // namespace alaitake
