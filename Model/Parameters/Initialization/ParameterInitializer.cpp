#include "Model/Parameters/Initialization/ParameterInitializer.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace alaitake {
namespace {

constexpr double kTwoPower53 = 9007199254740992.0;
constexpr double kPi = 3.14159265358979323846;

}  // namespace

ParameterInitializer::ParameterInitializer(std::uint64_t seed)
    : mState(seed) {}

std::uint64_t ParameterInitializer::NextUInt64() noexcept {
    mState += 0x9E3779B97F4A7C15ULL;
    std::uint64_t value = mState;
    value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31U);
}

double ParameterInitializer::NextNormal() {
    if (mHasSpareNormal) {
        mHasSpareNormal = false;
        return mSpareNormal;
    }

    const double uniformOne =
        (static_cast<double>(NextUInt64() >> 11U) + 0.5) / kTwoPower53;
    const double uniformTwo =
        (static_cast<double>(NextUInt64() >> 11U) + 0.5) / kTwoPower53;
    const double radius = std::sqrt(-2.0 * std::log(uniformOne));
    const double angle = 2.0 * kPi * uniformTwo;
    mSpareNormal = radius * std::sin(angle);
    mHasSpareNormal = true;
    return radius * std::cos(angle);
}

Result<Weight> ParameterInitializer::CreateNormalWeight(
    const TensorShape& shape,
    double standardDeviation,
    DataType dataType) {
    if (!std::isfinite(standardDeviation) || standardDeviation < 0.0) {
        return Result<Weight>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Initialization standard deviation must be finite and non-negative"));
    }
    if (!IsFloatingDataType(dataType)) {
        return Result<Weight>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Normal weight initialization requires Float32 or Float64"));
    }

    Result<Tensor> tensorResult = Tensor::Zeros(dataType, shape);
    if (!tensorResult) {
        return Result<Weight>::Failure(tensorResult.Error());
    }
    Tensor tensor = std::move(tensorResult).Value();
    if (standardDeviation > 0.0) {
        if (tensor.IsTyped<float>()) {
            float* data = tensor.Data<float>();
            for (std::size_t index = 0; index < tensor.NumElements(); ++index) {
                data[index] =
                    static_cast<float>(NextNormal() * standardDeviation);
            }
        } else {
            double* data = tensor.Data<double>();
            for (std::size_t index = 0; index < tensor.NumElements(); ++index) {
                data[index] = NextNormal() * standardDeviation;
            }
        }
    }
    return Weight::Create(std::move(tensor));
}

Result<Weight> ParameterInitializer::CreateOnesWeight(const TensorShape& shape,
                                                       DataType dataType) {
    if (!IsFloatingDataType(dataType)) {
        return Result<Weight>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Weight initialization requires Float32 or Float64"));
    }
    Result<Tensor> tensorResult = Tensor::Zeros(dataType, shape);
    if (!tensorResult) {
        return Result<Weight>::Failure(tensorResult.Error());
    }
    Tensor tensor = std::move(tensorResult).Value();
    if (tensor.IsTyped<float>()) {
        float* data = tensor.Data<float>();
        for (std::size_t index = 0; index < tensor.NumElements(); ++index) {
            data[index] = 1.0F;
        }
    } else {
        double* data = tensor.Data<double>();
        for (std::size_t index = 0; index < tensor.NumElements(); ++index) {
            data[index] = 1.0;
        }
    }
    return Weight::Create(std::move(tensor));
}

Result<Bias> ParameterInitializer::CreateZeroBias(const TensorShape& shape,
                                                   DataType dataType) {
    if (!IsFloatingDataType(dataType)) {
        return Result<Bias>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Bias initialization requires Float32 or Float64"));
    }
    Result<Tensor> tensorResult = Tensor::Zeros(dataType, shape);
    if (!tensorResult) {
        return Result<Bias>::Failure(tensorResult.Error());
    }
    return Bias::Create(std::move(tensorResult).Value());
}

}  // namespace alaitake
