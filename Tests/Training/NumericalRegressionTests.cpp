#include "Core/Numerical/TensorShape.h"
#include "Tests/TestHarness.h"
#include "Training/Gradients/GradientCheck.h"
#include "Training/Gradients/GradientClipping.h"
#include "Training/Optimization/AdamW.h"
#include "Training/Pretraining/CrossEntropyLoss.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

template <typename T>
T Require(alaitake::Result<T> result) {
    if (!result) throw std::runtime_error(result.Error().ToString());
    return std::move(result).Value();
}

void Require(alaitake::Status status) {
    if (!status) throw std::runtime_error(status.ToString());
}

alaitake::Tensor Floating(alaitake::DataType type, std::initializer_list<std::size_t> shape,
                          double value) {
    auto tensor = Require(alaitake::Tensor::Zeros(type, Require(alaitake::TensorShape::Create(shape))));
    for (std::size_t i = 0; i < tensor.NumElements(); ++i) {
        if (type == alaitake::DataType::Float32) tensor.Data<float>()[i] = static_cast<float>(value);
        else tensor.Data<double>()[i] = value;
    }
    return tensor;
}

}  // namespace

ALAITAKE_TEST_CASE(CrossEntropyPreservesLargeCommonOffset) {
    for (const auto type : {alaitake::DataType::Float32, alaitake::DataType::Float64}) {
        auto logits = Require(alaitake::CreateParameter(Floating(type, {1, 1, 3}, 1e20)));
        auto targets = Require(alaitake::Tensor::Zeros(alaitake::DataType::Int32,
            Require(alaitake::TensorShape::Create({1, 1}))));
        auto loss = Require(alaitake::CrossEntropyLoss(logits, targets));
        const double value = type == alaitake::DataType::Float32
            ? static_cast<double>(loss.Value().Data<float>()[0]) : loss.Value().Data<double>()[0];
        ALAITAKE_EXPECT_NEAR(value, std::log(3.0), 1e-6);
        Require(loss.Backward());
        const double gradient = type == alaitake::DataType::Float32
            ? static_cast<double>(logits.Gradient().Data<float>()[0]) : logits.Gradient().Data<double>()[0];
        ALAITAKE_EXPECT_NEAR(gradient, -2.0 / 3.0, 1e-6);
    }
}

ALAITAKE_TEST_CASE(GradientCheckRejectsNonFiniteLossesAndGradients) {
    auto parameter = Require(alaitake::CreateParameter(Floating(alaitake::DataType::Float64, {1}, 1.0)));
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto badLoss = alaitake::CheckGradients({parameter}, [nan](const std::vector<alaitake::Variable>& values) {
        return alaitake::Scale(values[0], nan);
    });
    ALAITAKE_EXPECT_FALSE(badLoss);

    auto badGradient = alaitake::CheckGradients({parameter}, [nan](const std::vector<alaitake::Variable>& values) {
        auto alias = values[0];
        const auto gradient = Floating(alaitake::DataType::Float64, {1}, nan);
        const auto status = alias.AccumulateGradient(gradient);
        if (!status) return alaitake::Result<alaitake::Variable>::Failure(status);
        return alaitake::Sum(values[0]);
    });
    ALAITAKE_EXPECT_FALSE(badGradient);

    auto badPerturbation = alaitake::CheckGradients({parameter}, [nan](const std::vector<alaitake::Variable>& values) {
        if (values[0].Value().Data<double>()[0] > 1.0) return alaitake::Scale(values[0], nan);
        return alaitake::Sum(values[0]);
    });
    ALAITAKE_EXPECT_FALSE(badPerturbation);
}

ALAITAKE_TEST_CASE(ClippingRejectsNonFiniteNormWithoutChangingGradients) {
    auto first = Require(alaitake::CreateParameter(Floating(alaitake::DataType::Float64, {1}, 1.0)));
    auto second = Require(alaitake::CreateParameter(Floating(alaitake::DataType::Float64, {1}, 2.0)));
    Require(first.AccumulateGradient(Floating(alaitake::DataType::Float64, {1}, 3.0)));
    Require(second.AccumulateGradient(Floating(alaitake::DataType::Float64, {1},
        std::numeric_limits<double>::quiet_NaN())));
    ALAITAKE_EXPECT_FALSE(alaitake::ClipGradientsByGlobalNorm({first, second}, 1.0));
    ALAITAKE_EXPECT_NEAR(first.Gradient().Data<double>()[0], 3.0, 0.0);
    ALAITAKE_EXPECT_TRUE(std::isnan(second.Gradient().Data<double>()[0]));
}

ALAITAKE_TEST_CASE(AdamWRejectsInvalidUpdatesWithoutPartialMutation) {
    auto first = Require(alaitake::CreateParameter(Floating(alaitake::DataType::Float32, {1}, 1.0)));
    auto second = Require(alaitake::CreateParameter(Floating(alaitake::DataType::Float32, {1}, 2.0)));
    auto optimizer = Require(alaitake::AdamWOptimizer::Create({first, second}, {}));
    Require(first.AccumulateGradient(Floating(alaitake::DataType::Float32, {1}, 1.0)));
    for (const double invalid : {std::numeric_limits<double>::quiet_NaN(), 1e30}) {
        second.ZeroGradient();
        Require(second.AccumulateGradient(Floating(alaitake::DataType::Float32, {1}, invalid)));
        ALAITAKE_EXPECT_FALSE(optimizer.Step());
        ALAITAKE_EXPECT_EQ(optimizer.StepCount(), std::size_t{0});
        ALAITAKE_EXPECT_NEAR(first.Value().Data<float>()[0], 1.0, 0.0);
        ALAITAKE_EXPECT_NEAR(second.Value().Data<float>()[0], 2.0, 0.0);
        const auto state = optimizer.State();
        ALAITAKE_EXPECT_NEAR(state.firstMoments[0].Data<float>()[0], 0.0, 0.0);
        ALAITAKE_EXPECT_NEAR(state.secondMoments[0].Data<float>()[0], 0.0, 0.0);
    }
    second.ZeroGradient();
    Require(second.AccumulateGradient(Floating(alaitake::DataType::Float32, {1}, 1.0)));
    Require(optimizer.Step());
    ALAITAKE_EXPECT_EQ(optimizer.StepCount(), std::size_t{1});
    ALAITAKE_EXPECT_TRUE(first.Value().Data<float>()[0] < 1.0F);
}
