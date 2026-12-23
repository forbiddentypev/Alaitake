#include "Core/Numerical/Tensor.h"
#include "Core/Numerical/TensorShape.h"
#include "Core/Result.h"
#include "Core/Status.h"
#include "Tests/TestHarness.h"
#include "Training/Gradients/ComputationalGraph.h"
#include "Training/Gradients/GradientCheck.h"
#include "Training/Gradients/GradientClipping.h"
#include "Training/Optimization/AdamW.h"
#include "Training/Optimization/LearningRateScheduler.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

template <typename T>
alaitake::Tensor MakeTensor(std::initializer_list<std::size_t> dimensions,
                            std::initializer_list<T> values) {
    const alaitake::Result<alaitake::TensorShape> shapeResult =
        alaitake::TensorShape::Create(dimensions);
    if (!shapeResult) {
        throw std::runtime_error("Test setup failed: " + shapeResult.Error().ToString());
    }

    alaitake::Result<alaitake::Tensor> tensorResult =
        alaitake::Tensor::Zeros(alaitake::DataTypeOf<T>(), shapeResult.Value());
    if (!tensorResult) {
        throw std::runtime_error("Test setup failed: " + tensorResult.Error().ToString());
    }

    alaitake::Tensor tensor = std::move(tensorResult).Value();
    if (tensor.NumElements() != values.size()) {
        throw std::runtime_error("Test setup failed: tensor element count mismatch");
    }

    T* data = tensor.Data<T>();
    std::size_t index = 0;
    for (const T value : values) {
        data[index] = value;
        ++index;
    }
    return tensor;
}

alaitake::Variable RequireParameter(alaitake::Tensor value) {
    alaitake::Result<alaitake::Variable> result =
        alaitake::CreateParameter(std::move(value));
    if (!result) {
        throw std::runtime_error("Test setup failed: " + result.Error().ToString());
    }
    return std::move(result).Value();
}

alaitake::Variable RequireConstant(alaitake::Tensor value) {
    alaitake::Result<alaitake::Variable> result =
        alaitake::CreateConstant(std::move(value));
    if (!result) {
        throw std::runtime_error("Test setup failed: " + result.Error().ToString());
    }
    return std::move(result).Value();
}

alaitake::Variable RequireVariable(alaitake::Result<alaitake::Variable> result) {
    if (!result) {
        throw std::runtime_error("Test setup failed: " + result.Error().ToString());
    }
    return std::move(result).Value();
}

double ReadElement(const alaitake::Tensor& tensor, std::size_t index) {
    if (tensor.IsTyped<float>()) {
        return static_cast<double>(tensor.Data<float>()[index]);
    }
    if (tensor.IsTyped<double>()) {
        return tensor.Data<double>()[index];
    }
    if (tensor.IsTyped<std::int32_t>()) {
        return static_cast<double>(tensor.Data<std::int32_t>()[index]);
    }
    if (tensor.IsTyped<std::int64_t>()) {
        return static_cast<double>(tensor.Data<std::int64_t>()[index]);
    }
    if (tensor.IsTyped<std::uint8_t>()) {
        return static_cast<double>(tensor.Data<std::uint8_t>()[index]);
    }
    throw std::runtime_error("Test setup failed: tensor has an unknown data type");
}

void ExpectTensorElementsNear(const alaitake::Tensor& actual,
                              std::initializer_list<double> expected,
                              double tolerance,
                              const char* file,
                              int line) {
    if (actual.NumElements() != expected.size()) {
        alaitake::tests::RecordFailure(file, line,
                                       "Expected tensor element count to match");
        return;
    }
    std::size_t index = 0;
    for (const double expectedValue : expected) {
        const double actualValue = ReadElement(actual, index);
        alaitake::tests::ExpectNear(actualValue, expectedValue, tolerance,
                                    "tensor element", "expected value", file, line);
        ++index;
    }
}

#define EXPECT_TENSOR_NEAR(Actual, Tolerance, ...)                                     \
    ExpectTensorElementsNear((Actual), std::initializer_list<double>{__VA_ARGS__},     \
                             (Tolerance), __FILE__, __LINE__)

alaitake::ScalarLossFunction MakeLinearMeanSquaredErrorLoss(
    alaitake::Tensor inputs,
    alaitake::Tensor targets) {
    const alaitake::TensorShape& inputShape = inputs.Shape();
    const std::size_t sampleCount =
        inputShape.Rank() > 0 ? inputShape.Dimension(0) : 0;
    return [inputs = std::move(inputs), targets = std::move(targets),
            sampleCount](const std::vector<alaitake::Variable>& parameters)
               -> alaitake::Result<alaitake::Variable> {
        if (parameters.size() != 1 || sampleCount == 0) {
            return alaitake::Result<alaitake::Variable>::Failure(alaitake::Status::Failure(
                alaitake::ErrorCode::InvalidArgument,
                "Mean squared error loss requires one weight parameter and samples"));
        }

        alaitake::Result<alaitake::Variable> inputConstant =
            alaitake::CreateConstant(inputs);
        if (!inputConstant) {
            return alaitake::Result<alaitake::Variable>::Failure(inputConstant.Error());
        }
        alaitake::Result<alaitake::Variable> targetConstant =
            alaitake::CreateConstant(targets);
        if (!targetConstant) {
            return alaitake::Result<alaitake::Variable>::Failure(targetConstant.Error());
        }

        alaitake::Result<alaitake::Variable> predictions =
            alaitake::MatrixMultiply(inputConstant.Value(), parameters[0]);
        if (!predictions) {
            return alaitake::Result<alaitake::Variable>::Failure(predictions.Error());
        }
        alaitake::Result<alaitake::Variable> difference =
            alaitake::Subtract(predictions.Value(), targetConstant.Value());
        if (!difference) {
            return alaitake::Result<alaitake::Variable>::Failure(difference.Error());
        }
        alaitake::Result<alaitake::Variable> squared =
            alaitake::Multiply(difference.Value(), difference.Value());
        if (!squared) {
            return alaitake::Result<alaitake::Variable>::Failure(squared.Error());
        }
        alaitake::Result<alaitake::Variable> sum = alaitake::Sum(squared.Value());
        if (!sum) {
            return alaitake::Result<alaitake::Variable>::Failure(sum.Error());
        }
        return alaitake::Scale(sum.Value(),
                               1.0 / static_cast<double>(sampleCount));
    };
}

struct LinearTrainingOutcome {
    double initialLoss = 0.0;
    double finalLoss = 0.0;
    double weight0 = 0.0;
    double weight1 = 0.0;
    std::size_t optimizerSteps = 0;
};

LinearTrainingOutcome RunLinearRegressionTraining() {
    alaitake::Variable weight =
        RequireParameter(MakeTensor<double>({2, 1}, {0.2, -0.2}));
    std::vector<alaitake::Variable> parameters{weight};

    const alaitake::Tensor inputs =
        MakeTensor<double>({4, 2}, {1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0});
    const alaitake::Tensor targets =
        MakeTensor<double>({4, 1}, {1.5, -2.0, -0.5, 5.0});
    const alaitake::ScalarLossFunction lossFunction =
        MakeLinearMeanSquaredErrorLoss(inputs, targets);

    alaitake::AdamWConfig optimizerConfig;
    optimizerConfig.learningRate = 0.1;
    optimizerConfig.beta1 = 0.9;
    optimizerConfig.beta2 = 0.999;
    optimizerConfig.epsilon = 1.0e-8;
    optimizerConfig.weightDecay = 0.0;
    alaitake::Result<alaitake::AdamWOptimizer> optimizerResult =
        alaitake::AdamWOptimizer::Create(parameters, optimizerConfig);
    if (!optimizerResult) {
        throw std::runtime_error("Test setup failed: " +
                                 optimizerResult.Error().ToString());
    }
    alaitake::AdamWOptimizer optimizer = std::move(optimizerResult).Value();

    alaitake::LearningRateScheduleConfig scheduleConfig;
    scheduleConfig.initialLearningRate = 0.1;
    scheduleConfig.minimumLearningRate = 0.01;
    scheduleConfig.warmupSteps = 10;
    scheduleConfig.totalSteps = 200;
    alaitake::Result<alaitake::LearningRateScheduler> schedulerResult =
        alaitake::LearningRateScheduler::Create(scheduleConfig);
    if (!schedulerResult) {
        throw std::runtime_error("Test setup failed: " +
                                 schedulerResult.Error().ToString());
    }
    const alaitake::LearningRateScheduler scheduler =
        std::move(schedulerResult).Value();

    LinearTrainingOutcome outcome;
    constexpr std::size_t kTrainingSteps = 200;
    for (std::size_t step = 0; step < kTrainingSteps; ++step) {
        alaitake::Result<alaitake::Variable> loss =
            lossFunction(parameters);
        if (!loss) {
            throw std::runtime_error("Test setup failed: " +
                                     loss.Error().ToString());
        }
        const double lossValue = ReadElement(loss.Value().Value(), 0);
        if (step == 0) {
            outcome.initialLoss = lossValue;
        }

        const alaitake::Status backwardStatus = loss.Value().Backward();
        if (!backwardStatus) {
            throw std::runtime_error("Test setup failed: " +
                                     backwardStatus.ToString());
        }

        alaitake::Result<alaitake::GradientClipInfo> clipResult =
            alaitake::ClipGradientsByGlobalNorm(parameters, 5.0);
        if (!clipResult) {
            throw std::runtime_error("Test setup failed: " +
                                     clipResult.Error().ToString());
        }

        const alaitake::Status rateStatus =
            optimizer.SetLearningRate(scheduler.LearningRateAt(step));
        if (!rateStatus) {
            throw std::runtime_error("Test setup failed: " + rateStatus.ToString());
        }
        const alaitake::Status stepStatus = optimizer.Step();
        if (!stepStatus) {
            throw std::runtime_error("Test setup failed: " + stepStatus.ToString());
        }
        optimizer.ZeroGradients();
    }

    alaitake::Result<alaitake::Variable> finalLoss = lossFunction(parameters);
    if (!finalLoss) {
        throw std::runtime_error("Test setup failed: " +
                                 finalLoss.Error().ToString());
    }
    outcome.finalLoss = ReadElement(finalLoss.Value().Value(), 0);
    outcome.weight0 = ReadElement(weight.Value(), 0);
    outcome.weight1 = ReadElement(weight.Value(), 1);
    outcome.optimizerSteps = optimizer.StepCount();
    return outcome;
}

}  // namespace

using namespace alaitake;

ALAITAKE_TEST_CASE(ComputationalGraphCreatesAndTracksVariables) {
    Variable parameter =
        RequireParameter(MakeTensor<float>({2}, {1.0F, 2.0F}));
    ALAITAKE_EXPECT_TRUE(parameter.RequiresGradient());
    ALAITAKE_EXPECT_FALSE(parameter.HasGradient());
    ALAITAKE_EXPECT_TRUE(parameter.MutableGradient() == nullptr);
    ALAITAKE_EXPECT_TRUE(parameter.Value().IsTyped<float>());
    EXPECT_TENSOR_NEAR(parameter.Value(), 1e-7, 1.0, 2.0);

    parameter.MutableValue().Data<float>()[1] = 9.0F;
    ALAITAKE_EXPECT_NEAR(parameter.Value().Data<float>()[1], 9.0, 1e-7);

    bool gradientThrew = false;
    try {
        (void)parameter.Gradient();
    } catch (const std::logic_error&) {
        gradientThrew = true;
    }
    ALAITAKE_EXPECT_TRUE(gradientThrew);

    Status accumulateStatus =
        parameter.AccumulateGradient(MakeTensor<float>({2}, {0.5F, 1.5F}));
    ALAITAKE_EXPECT_TRUE(accumulateStatus.IsOk());
    ALAITAKE_EXPECT_TRUE(parameter.HasGradient());
    EXPECT_TENSOR_NEAR(parameter.Gradient(), 1e-7, 0.5, 1.5);

    Variable alias = parameter;
    ALAITAKE_EXPECT_TRUE(alias.HasGradient());
    EXPECT_TENSOR_NEAR(alias.Gradient(), 1e-7, 0.5, 1.5);
    accumulateStatus =
        alias.AccumulateGradient(MakeTensor<float>({2}, {0.5F, -0.5F}));
    ALAITAKE_EXPECT_TRUE(accumulateStatus.IsOk());
    EXPECT_TENSOR_NEAR(parameter.Gradient(), 1e-7, 1.0, 1.0);

    Tensor* mutableGradient = parameter.MutableGradient();
    ALAITAKE_EXPECT_TRUE(mutableGradient != nullptr);
    mutableGradient->Data<float>()[0] = 4.0F;
    ALAITAKE_EXPECT_NEAR(parameter.Gradient().Data<float>()[0], 4.0, 1e-7);

    const Status wrongShape =
        parameter.AccumulateGradient(MakeTensor<float>({3}, {1.0F, 2.0F, 3.0F}));
    ALAITAKE_EXPECT_EQ(wrongShape.Code(), ErrorCode::InvalidArgument);
    const Status wrongType =
        parameter.AccumulateGradient(MakeTensor<double>({2}, {1.0, 2.0}));
    ALAITAKE_EXPECT_EQ(wrongType.Code(), ErrorCode::InvalidArgument);

    parameter.ZeroGradient();
    ALAITAKE_EXPECT_FALSE(parameter.HasGradient());
    ALAITAKE_EXPECT_TRUE(alias.MutableGradient() == nullptr);

    Variable constant =
        RequireConstant(MakeTensor<double>({1}, {3.0}));
    ALAITAKE_EXPECT_FALSE(constant.RequiresGradient());
    ALAITAKE_EXPECT_FALSE(constant.HasGradient());
    const Status constantGradient =
        constant.AccumulateGradient(MakeTensor<double>({1}, {1.0}));
    ALAITAKE_EXPECT_EQ(constantGradient.Code(), ErrorCode::InvalidArgument);

    const Result<Variable> intParameter =
        CreateParameter(MakeTensor<std::int32_t>({2}, {1, 2}));
    ALAITAKE_EXPECT_FALSE(intParameter.IsOk());
    ALAITAKE_EXPECT_EQ(intParameter.Error().Code(), ErrorCode::NotSupported);

    const Result<Variable> byteConstant =
        CreateConstant(MakeTensor<std::uint8_t>({2}, {1U, 2U}));
    ALAITAKE_EXPECT_FALSE(byteConstant.IsOk());
    ALAITAKE_EXPECT_EQ(byteConstant.Error().Code(), ErrorCode::NotSupported);

    Variable scalar =
        RequireParameter(MakeTensor<double>(std::initializer_list<std::size_t>{},
                                            {2.5}));
    ALAITAKE_EXPECT_TRUE(scalar.Value().Shape().IsScalar());
    ALAITAKE_EXPECT_TRUE(scalar.Backward().IsOk());
    EXPECT_TENSOR_NEAR(scalar.Gradient(), 1e-12, 1.0);
    scalar.ZeroGradient();
    ALAITAKE_EXPECT_TRUE(scalar.Backward().IsOk());
    EXPECT_TENSOR_NEAR(scalar.Gradient(), 1e-12, 1.0);
}

ALAITAKE_TEST_CASE(ComputationalGraphForwardOperationsComputeValues) {
    Variable x = RequireConstant(MakeTensor<float>({2, 2}, {1.0F, 2.0F, 3.0F, 4.0F}));
    Variable y =
        RequireConstant(MakeTensor<float>({2, 2}, {5.0F, 6.0F, 7.0F, 8.0F}));

    Result<Variable> sum = Add(x, y);
    ALAITAKE_EXPECT_TRUE(sum.IsOk());
    EXPECT_TENSOR_NEAR(sum.Value().Value(), 1e-6, 6.0, 8.0, 10.0, 12.0);

    Result<Variable> difference = Subtract(x, y);
    ALAITAKE_EXPECT_TRUE(difference.IsOk());
    EXPECT_TENSOR_NEAR(difference.Value().Value(), 1e-6, -4.0, -4.0, -4.0, -4.0);

    Result<Variable> product = Multiply(x, y);
    ALAITAKE_EXPECT_TRUE(product.IsOk());
    EXPECT_TENSOR_NEAR(product.Value().Value(), 1e-6, 5.0, 12.0, 21.0, 32.0);

    Result<Variable> scaled = Scale(x, 2.5);
    ALAITAKE_EXPECT_TRUE(scaled.IsOk());
    EXPECT_TENSOR_NEAR(scaled.Value().Value(), 1e-6, 2.5, 5.0, 7.5, 10.0);

    Result<Variable> total = Sum(x);
    ALAITAKE_EXPECT_TRUE(total.IsOk());
    ALAITAKE_EXPECT_TRUE(total.Value().Value().Shape().IsScalar());
    EXPECT_TENSOR_NEAR(total.Value().Value(), 1e-6, 10.0);

    Variable signedValues =
        RequireConstant(MakeTensor<float>({4}, {-1.0F, 2.0F, 0.0F, 3.0F}));
    Result<Variable> activated = Relu(signedValues);
    ALAITAKE_EXPECT_TRUE(activated.IsOk());
    EXPECT_TENSOR_NEAR(activated.Value().Value(), 1e-6, 0.0, 2.0, 0.0, 3.0);

    Variable matrixLeft =
        RequireConstant(MakeTensor<float>({2, 3}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}));
    Variable matrixRight =
        RequireConstant(MakeTensor<float>({3, 2}, {7.0F, 8.0F, 9.0F, 10.0F, 11.0F, 12.0F}));
    Result<Variable> matrixProduct = MatrixMultiply(matrixLeft, matrixRight);
    ALAITAKE_EXPECT_TRUE(matrixProduct.IsOk());
    EXPECT_TENSOR_NEAR(matrixProduct.Value().Value(), 1e-4, 58.0, 64.0, 139.0, 154.0);
    ALAITAKE_EXPECT_TRUE(matrixProduct.Value().RequiresGradient() == false);

    Variable vectorA = RequireConstant(MakeTensor<float>({3}, {1.0F, 2.0F, 3.0F}));
    Variable vectorB = RequireConstant(MakeTensor<float>({3}, {4.0F, 5.0F, 6.0F}));
    Result<Variable> dotProduct = Dot(vectorA, vectorB);
    ALAITAKE_EXPECT_TRUE(dotProduct.IsOk());
    ALAITAKE_EXPECT_TRUE(dotProduct.Value().Value().Shape().IsScalar());
    EXPECT_TENSOR_NEAR(dotProduct.Value().Value(), 1e-5, 32.0);

    const Result<Variable> shapeMismatch =
        Add(x, RequireConstant(MakeTensor<float>({4}, {1.0F, 2.0F, 3.0F, 4.0F})));
    ALAITAKE_EXPECT_FALSE(shapeMismatch.IsOk());
    ALAITAKE_EXPECT_EQ(shapeMismatch.Error().Code(), ErrorCode::InvalidArgument);

    const Result<Variable> typeMismatch =
        Multiply(x, RequireConstant(MakeTensor<double>({2, 2}, {1.0, 2.0, 3.0, 4.0})));
    ALAITAKE_EXPECT_FALSE(typeMismatch.IsOk());
    ALAITAKE_EXPECT_EQ(typeMismatch.Error().Code(), ErrorCode::InvalidArgument);

    const Result<Variable> matrixRankMismatch =
        MatrixMultiply(matrixLeft, vectorA);
    ALAITAKE_EXPECT_FALSE(matrixRankMismatch.IsOk());
    ALAITAKE_EXPECT_EQ(matrixRankMismatch.Error().Code(), ErrorCode::InvalidArgument);

    const Result<Variable> matrixInnerMismatch =
        MatrixMultiply(x, matrixRight);
    ALAITAKE_EXPECT_FALSE(matrixInnerMismatch.IsOk());
    ALAITAKE_EXPECT_EQ(matrixInnerMismatch.Error().Code(), ErrorCode::InvalidArgument);

    const Result<Variable> dotRankMismatch = Dot(x, y);
    ALAITAKE_EXPECT_FALSE(dotRankMismatch.IsOk());
    ALAITAKE_EXPECT_EQ(dotRankMismatch.Error().Code(), ErrorCode::InvalidArgument);

    const Result<Variable> dotLengthMismatch =
        Dot(vectorA, RequireConstant(MakeTensor<float>({2}, {1.0F, 2.0F})));
    ALAITAKE_EXPECT_FALSE(dotLengthMismatch.IsOk());
    ALAITAKE_EXPECT_EQ(dotLengthMismatch.Error().Code(), ErrorCode::InvalidArgument);
}

ALAITAKE_TEST_CASE(BackwardComputesElementwiseGradientsAndAccumulates) {
    Variable x =
        RequireParameter(MakeTensor<float>({4}, {-1.0F, 2.0F, 0.0F, 3.0F}));
    Variable y =
        RequireParameter(MakeTensor<float>({4}, {2.0F, -3.0F, 4.0F, 5.0F}));

    {
        Result<Variable> output = Sum(RequireVariable(Add(x, y)));
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(x.Gradient(), 1e-7, 1.0, 1.0, 1.0, 1.0);
        EXPECT_TENSOR_NEAR(y.Gradient(), 1e-7, 1.0, 1.0, 1.0, 1.0);
        x.ZeroGradient();
        y.ZeroGradient();
    }

    {
        Result<Variable> output = Sum(RequireVariable(Subtract(x, y)));
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(x.Gradient(), 1e-7, 1.0, 1.0, 1.0, 1.0);
        EXPECT_TENSOR_NEAR(y.Gradient(), 1e-7, -1.0, -1.0, -1.0, -1.0);
        x.ZeroGradient();
        y.ZeroGradient();
    }

    {
        Result<Variable> output = Sum(RequireVariable(Multiply(x, y)));
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(x.Gradient(), 1e-7, 2.0, -3.0, 4.0, 5.0);
        EXPECT_TENSOR_NEAR(y.Gradient(), 1e-7, -1.0, 2.0, 0.0, 3.0);
        x.ZeroGradient();
        y.ZeroGradient();
    }

    {
        Result<Variable> output = Sum(RequireVariable(Scale(x, 2.5)));
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(x.Gradient(), 1e-7, 2.5, 2.5, 2.5, 2.5);
        x.ZeroGradient();
    }

    {
        Result<Variable> output = Sum(RequireVariable(Relu(x)));
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(x.Gradient(), 1e-7, 0.0, 1.0, 0.0, 1.0);
        x.ZeroGradient();
    }

    {
        Result<Variable> output = Sum(x);
        ALAITAKE_EXPECT_TRUE(output.IsOk());
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(x.Gradient(), 1e-7, 1.0, 1.0, 1.0, 1.0);
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(x.Gradient(), 1e-7, 2.0, 2.0, 2.0, 2.0);
        x.ZeroGradient();
    }

    {
        Result<Variable> output = Sum(RequireVariable(Multiply(x, x)));
        ALAITAKE_EXPECT_TRUE(output.IsOk());
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(x.Gradient(), 1e-7, -2.0, 4.0, 0.0, 6.0);
        x.ZeroGradient();
    }

    {
        Result<Variable> output = Dot(x, x);
        ALAITAKE_EXPECT_TRUE(output.IsOk());
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(x.Gradient(), 1e-7, -2.0, 4.0, 0.0, 6.0);
        x.ZeroGradient();
    }

    {
        Result<Variable> nonScalar = Add(x, y);
        ALAITAKE_EXPECT_TRUE(nonScalar.IsOk());
        const Status status = nonScalar.Value().Backward();
        ALAITAKE_EXPECT_FALSE(status.IsOk());
        ALAITAKE_EXPECT_EQ(status.Code(), ErrorCode::InvalidArgument);
    }

    {
        Variable left =
            RequireConstant(MakeTensor<float>({2}, {1.0F, 2.0F}));
        Variable right =
            RequireConstant(MakeTensor<float>({2}, {3.0F, 4.0F}));
        Result<Variable> output = Sum(RequireVariable(Add(left, right)));
        ALAITAKE_EXPECT_TRUE(output.IsOk());
        const Status status = output.Value().Backward();
        ALAITAKE_EXPECT_FALSE(status.IsOk());
        ALAITAKE_EXPECT_EQ(status.Code(), ErrorCode::InvalidArgument);
    }
}

ALAITAKE_TEST_CASE(BackwardComputesMatrixAndDotGradients) {
    {
        Variable left =
            RequireParameter(MakeTensor<double>({2, 2}, {1.0, 2.0, 3.0, 4.0}));
        Variable right =
            RequireParameter(MakeTensor<double>({2, 2}, {5.0, 6.0, 7.0, 8.0}));
        Result<Variable> output = Sum(RequireVariable(MatrixMultiply(left, right)));
        ALAITAKE_EXPECT_TRUE(output.IsOk());
        EXPECT_TENSOR_NEAR(output.Value().Value(), 1e-10, 134.0);
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(left.Gradient(), 1e-10, 11.0, 15.0, 11.0, 15.0);
        EXPECT_TENSOR_NEAR(right.Gradient(), 1e-10, 4.0, 4.0, 6.0, 6.0);
    }

    {
        Variable left =
            RequireParameter(MakeTensor<double>({1, 2}, {2.0, 3.0}));
        Variable right =
            RequireParameter(MakeTensor<double>({2, 1}, {4.0, 5.0}));
        Result<Variable> output = Sum(RequireVariable(MatrixMultiply(left, right)));
        ALAITAKE_EXPECT_TRUE(output.IsOk());
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(left.Gradient(), 1e-10, 4.0, 5.0);
        EXPECT_TENSOR_NEAR(right.Gradient(), 1e-10, 2.0, 3.0);
    }

    {
        Variable left =
            RequireParameter(MakeTensor<float>({2, 3}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}));
        Variable right =
            RequireParameter(MakeTensor<float>({3, 2}, {7.0F, 8.0F, 9.0F, 10.0F, 11.0F, 12.0F}));
        Result<Variable> output = Sum(RequireVariable(MatrixMultiply(left, right)));
        ALAITAKE_EXPECT_TRUE(output.IsOk());
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(left.Gradient(), 1e-4, 15.0, 19.0, 23.0, 15.0, 19.0, 23.0);
        EXPECT_TENSOR_NEAR(right.Gradient(), 1e-4, 5.0, 5.0, 7.0, 7.0, 9.0, 9.0);
    }

    {
        Variable left =
            RequireParameter(MakeTensor<double>({3}, {1.0, 2.0, 3.0}));
        Variable right =
            RequireParameter(MakeTensor<double>({3}, {4.0, 5.0, 6.0}));
        Result<Variable> output = Dot(left, right);
        ALAITAKE_EXPECT_TRUE(output.IsOk());
        EXPECT_TENSOR_NEAR(output.Value().Value(), 1e-10, 32.0);
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        EXPECT_TENSOR_NEAR(left.Gradient(), 1e-10, 4.0, 5.0, 6.0);
        EXPECT_TENSOR_NEAR(right.Gradient(), 1e-10, 1.0, 2.0, 3.0);
    }

    {
        Variable left =
            RequireParameter(MakeTensor<float>({2, 2}, {1.0F, 2.0F, 3.0F, 4.0F}));
        Variable vector =
            RequireConstant(MakeTensor<float>({2}, {1.0F, 2.0F}));
        const Result<Variable> invalid = MatrixMultiply(left, vector);
        ALAITAKE_EXPECT_FALSE(invalid.IsOk());
        ALAITAKE_EXPECT_EQ(invalid.Error().Code(), ErrorCode::InvalidArgument);
    }

    {
        Variable left = RequireParameter(
            Tensor::Zeros(DataType::Float64,
                          TensorShape::Create({2, 0}).Value())
                .Value());
        Variable right = RequireParameter(
            Tensor::Zeros(DataType::Float64,
                          TensorShape::Create({0, 3}).Value())
                .Value());
        Result<Variable> output =
            Sum(RequireVariable(MatrixMultiply(left, right)));
        ALAITAKE_EXPECT_TRUE(output.IsOk());
        EXPECT_TENSOR_NEAR(output.Value().Value(), 1e-12, 0.0);
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        ALAITAKE_EXPECT_TRUE(left.HasGradient());
        ALAITAKE_EXPECT_TRUE(right.HasGradient());
        ALAITAKE_EXPECT_TRUE(left.Gradient().Shape() == left.Value().Shape());
        ALAITAKE_EXPECT_TRUE(right.Gradient().Shape() == right.Value().Shape());
        ALAITAKE_EXPECT_EQ(left.Gradient().NumElements(), std::size_t{0});
        ALAITAKE_EXPECT_EQ(right.Gradient().NumElements(), std::size_t{0});
    }

    {
        Variable left = RequireParameter(
            Tensor::Zeros(DataType::Float64,
                          TensorShape::Create({0}).Value())
                .Value());
        Variable right = RequireParameter(
            Tensor::Zeros(DataType::Float64,
                          TensorShape::Create({0}).Value())
                .Value());
        Result<Variable> output = Dot(left, right);
        ALAITAKE_EXPECT_TRUE(output.IsOk());
        EXPECT_TENSOR_NEAR(output.Value().Value(), 1e-12, 0.0);
        ALAITAKE_EXPECT_TRUE(output.Value().Backward().IsOk());
        ALAITAKE_EXPECT_TRUE(left.HasGradient());
        ALAITAKE_EXPECT_TRUE(right.HasGradient());
        ALAITAKE_EXPECT_EQ(left.Gradient().NumElements(), std::size_t{0});
        ALAITAKE_EXPECT_EQ(right.Gradient().NumElements(), std::size_t{0});
    }
}

ALAITAKE_TEST_CASE(GradientCheckValidatesFiniteDifferences) {
    {
        Variable p =
            RequireParameter(MakeTensor<double>({3}, {1.2, 2.0, 0.5}));
        Variable q =
            RequireParameter(MakeTensor<double>({3}, {0.5, 1.5, -0.5}));
        const std::vector<Variable> parameters{p, q};

        const ScalarLossFunction function =
            [](const std::vector<Variable>& values) -> Result<Variable> {
            Result<Variable> activated = Relu(values[0]);
            if (!activated) {
                return Result<Variable>::Failure(activated.Error());
            }
            Result<Variable> interaction =
                Multiply(activated.Value(), values[1]);
            if (!interaction) {
                return Result<Variable>::Failure(interaction.Error());
            }
            Result<Variable> scaled = Scale(values[0], 0.5);
            if (!scaled) {
                return Result<Variable>::Failure(scaled.Error());
            }
            Result<Variable> combined = Add(interaction.Value(), scaled.Value());
            if (!combined) {
                return Result<Variable>::Failure(combined.Error());
            }
            return Sum(combined.Value());
        };

        GradientCheckOptions options;
        options.epsilon = 1.0e-6;
        options.absoluteTolerance = 1.0e-7;
        options.relativeTolerance = 1.0e-6;
        const Result<GradientCheckReport> report =
            CheckGradients(parameters, function, options);
        ALAITAKE_EXPECT_TRUE(report.IsOk());
        ALAITAKE_EXPECT_TRUE(report.Value().passed);
        ALAITAKE_EXPECT_EQ(report.Value().checkedElementCount, std::size_t{6});
        ALAITAKE_EXPECT_TRUE(report.Value().maximumAbsoluteError < 1.0e-6);
    }

    {
        Variable p =
            RequireParameter(MakeTensor<float>({2}, {1.5F, -2.5F}));
        Variable q =
            RequireParameter(MakeTensor<float>({2}, {0.5F, -1.0F}));
        const std::vector<Variable> parameters{p, q};
        const ScalarLossFunction function =
            [](const std::vector<Variable>& values) -> Result<Variable> {
            Result<Variable> squared = Multiply(values[0], values[0]);
            if (!squared) {
                return Result<Variable>::Failure(squared.Error());
            }
            Result<Variable> scaled = Scale(values[1], 3.0);
            if (!scaled) {
                return Result<Variable>::Failure(scaled.Error());
            }
            Result<Variable> combined = Add(squared.Value(), scaled.Value());
            if (!combined) {
                return Result<Variable>::Failure(combined.Error());
            }
            return Sum(combined.Value());
        };

        GradientCheckOptions options;
        options.epsilon = 1.0e-2;
        options.absoluteTolerance = 1.0e-2;
        options.relativeTolerance = 2.0e-2;
        const Result<GradientCheckReport> report =
            CheckGradients(parameters, function, options);
        ALAITAKE_EXPECT_TRUE(report.IsOk());
        ALAITAKE_EXPECT_TRUE(report.Value().passed);
        ALAITAKE_EXPECT_EQ(report.Value().checkedElementCount, std::size_t{4});
    }

    {
        Variable weight =
            RequireParameter(MakeTensor<double>({2, 1}, {0.2, -0.2}));
        const Tensor inputs =
            MakeTensor<double>({4, 2}, {1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0});
        const Tensor targets =
            MakeTensor<double>({4, 1}, {1.5, -2.0, -0.5, 5.0});
        const ScalarLossFunction function =
            MakeLinearMeanSquaredErrorLoss(inputs, targets);

        GradientCheckOptions options;
        options.epsilon = 1.0e-5;
        options.absoluteTolerance = 1.0e-6;
        options.relativeTolerance = 1.0e-5;
        const Result<GradientCheckReport> report =
            CheckGradients({weight}, function, options);
        ALAITAKE_EXPECT_TRUE(report.IsOk());
        ALAITAKE_EXPECT_TRUE(report.Value().passed);
        ALAITAKE_EXPECT_EQ(report.Value().checkedElementCount, std::size_t{2});
    }

    {
        Variable p =
            RequireParameter(MakeTensor<double>({2}, {1.0, 2.0}));
        const std::vector<Variable> parameters{p};
        const ScalarLossFunction faultyFunction =
            [](const std::vector<Variable>& values) -> Result<Variable> {
            // Simulate a faulty analytic gradient to verify that the checker
            // detects disagreement with finite differences.
            const Status injectStatus = const_cast<Variable&>(values[0])
                                            .AccumulateGradient(
                                                MakeTensor<double>({2}, {5.0, 5.0}));
            if (!injectStatus) {
                return Result<Variable>::Failure(injectStatus);
            }
            return Sum(values[0]);
        };

        GradientCheckOptions options;
        options.epsilon = 1.0e-5;
        options.absoluteTolerance = 1.0e-6;
        options.relativeTolerance = 1.0e-5;
        const Result<GradientCheckReport> report =
            CheckGradients(parameters, faultyFunction, options);
        ALAITAKE_EXPECT_TRUE(report.IsOk());
        ALAITAKE_EXPECT_FALSE(report.Value().passed);
        ALAITAKE_EXPECT_EQ(report.Value().checkedElementCount, std::size_t{2});
        ALAITAKE_EXPECT_NEAR(report.Value().maximumAbsoluteError, 5.0, 1e-6);
    }

    {
        Variable p =
            RequireParameter(MakeTensor<double>({2}, {1.0, 2.0}));
        const std::vector<Variable> parameters{p};
        const ScalarLossFunction function =
            [](const std::vector<Variable>& values) -> Result<Variable> {
            return Sum(values[0]);
        };

        const std::vector<Variable> emptyParameters;
        const Result<GradientCheckReport> emptyReport =
            CheckGradients(emptyParameters, function, GradientCheckOptions{});
        ALAITAKE_EXPECT_FALSE(emptyReport.IsOk());
        ALAITAKE_EXPECT_EQ(emptyReport.Error().Code(), ErrorCode::InvalidArgument);

        GradientCheckOptions badEpsilon;
        badEpsilon.epsilon = 0.0;
        const Result<GradientCheckReport> epsilonReport =
            CheckGradients(parameters, function, badEpsilon);
        ALAITAKE_EXPECT_FALSE(epsilonReport.IsOk());
        ALAITAKE_EXPECT_EQ(epsilonReport.Error().Code(), ErrorCode::InvalidArgument);

        badEpsilon.epsilon = -1.0;
        const Result<GradientCheckReport> negativeEpsilonReport =
            CheckGradients(parameters, function, badEpsilon);
        ALAITAKE_EXPECT_FALSE(negativeEpsilonReport.IsOk());
        ALAITAKE_EXPECT_EQ(negativeEpsilonReport.Error().Code(),
                           ErrorCode::InvalidArgument);

        GradientCheckOptions badTolerance;
        badTolerance.absoluteTolerance = -1.0;
        const Result<GradientCheckReport> toleranceReport =
            CheckGradients(parameters, function, badTolerance);
        ALAITAKE_EXPECT_FALSE(toleranceReport.IsOk());
        ALAITAKE_EXPECT_EQ(toleranceReport.Error().Code(), ErrorCode::InvalidArgument);

        const std::vector<Variable> constants{
            RequireConstant(MakeTensor<double>({2}, {1.0, 2.0}))};
        const Result<GradientCheckReport> constantReport =
            CheckGradients(constants, function, GradientCheckOptions{});
        ALAITAKE_EXPECT_FALSE(constantReport.IsOk());
        ALAITAKE_EXPECT_EQ(constantReport.Error().Code(), ErrorCode::InvalidArgument);

        const ScalarLossFunction nonScalarFunction =
            [](const std::vector<Variable>& values) -> Result<Variable> {
            return Result<Variable>::Success(values[0]);
        };
        const Result<GradientCheckReport> nonScalarReport =
            CheckGradients(parameters, nonScalarFunction, GradientCheckOptions{});
        ALAITAKE_EXPECT_FALSE(nonScalarReport.IsOk());
        ALAITAKE_EXPECT_EQ(nonScalarReport.Error().Code(), ErrorCode::InvalidArgument);

        Variable scalarConstant =
            RequireConstant(MakeTensor<double>(
                std::initializer_list<std::size_t>{}, {1.0}));
        const ScalarLossFunction constantFunction =
            [scalarConstant](const std::vector<Variable>&) -> Result<Variable> {
            return Result<Variable>::Success(scalarConstant);
        };
        const Result<GradientCheckReport> constantOutputReport =
            CheckGradients(parameters, constantFunction, GradientCheckOptions{});
        ALAITAKE_EXPECT_FALSE(constantOutputReport.IsOk());
        ALAITAKE_EXPECT_EQ(constantOutputReport.Error().Code(),
                           ErrorCode::InvalidArgument);

        const ScalarLossFunction failingFunction =
            [](const std::vector<Variable>&) -> Result<Variable> {
            return Result<Variable>::Failure(
                Status::Failure(ErrorCode::NotFound, "missing output"));
        };
        const Result<GradientCheckReport> failingReport =
            CheckGradients(parameters, failingFunction, GradientCheckOptions{});
        ALAITAKE_EXPECT_FALSE(failingReport.IsOk());
        ALAITAKE_EXPECT_EQ(failingReport.Error().Code(), ErrorCode::NotFound);

        const std::vector<Variable> floatParameters{
            RequireParameter(MakeTensor<float>({2}, {1.0F, 2.0F}))};
        GradientCheckOptions tinyEpsilon;
        tinyEpsilon.epsilon = 1.0e-10;
        const Result<GradientCheckReport> tinyReport =
            CheckGradients(floatParameters, function, tinyEpsilon);
        ALAITAKE_EXPECT_FALSE(tinyReport.IsOk());
        ALAITAKE_EXPECT_EQ(tinyReport.Error().Code(), ErrorCode::InvalidArgument);
    }
}

ALAITAKE_TEST_CASE(AdamWUpdatesParametersCorrectly) {
    {
        const AdamWConfig invalid = AdamWConfig{};
        AdamWConfig config = invalid;
        config.learningRate = 0.0;
        Variable parameter =
            RequireParameter(MakeTensor<double>({1}, {1.0}));
        ALAITAKE_EXPECT_EQ(AdamWOptimizer::Create({parameter}, config).Error().Code(),
                           ErrorCode::InvalidArgument);

        config = AdamWConfig{};
        config.beta1 = 1.0;
        ALAITAKE_EXPECT_EQ(AdamWOptimizer::Create({parameter}, config).Error().Code(),
                           ErrorCode::InvalidArgument);

        config = AdamWConfig{};
        config.beta2 = 1.0;
        ALAITAKE_EXPECT_EQ(AdamWOptimizer::Create({parameter}, config).Error().Code(),
                           ErrorCode::InvalidArgument);

        config = AdamWConfig{};
        config.epsilon = 0.0;
        ALAITAKE_EXPECT_EQ(AdamWOptimizer::Create({parameter}, config).Error().Code(),
                           ErrorCode::InvalidArgument);

        config = AdamWConfig{};
        config.weightDecay = -0.1;
        ALAITAKE_EXPECT_EQ(AdamWOptimizer::Create({parameter}, config).Error().Code(),
                           ErrorCode::InvalidArgument);

        config = AdamWConfig{};
        config.learningRate = std::numeric_limits<double>::quiet_NaN();
        ALAITAKE_EXPECT_EQ(AdamWOptimizer::Create({parameter}, config).Error().Code(),
                           ErrorCode::InvalidArgument);

        const std::vector<Variable> empty;
        ALAITAKE_EXPECT_EQ(AdamWOptimizer::Create(empty, AdamWConfig{}).Error().Code(),
                           ErrorCode::InvalidArgument);

        Variable constant =
            RequireConstant(MakeTensor<double>({1}, {1.0}));
        ALAITAKE_EXPECT_EQ(
            AdamWOptimizer::Create({constant}, AdamWConfig{}).Error().Code(),
            ErrorCode::InvalidArgument);

        ALAITAKE_EXPECT_EQ(
            AdamWOptimizer::Create({parameter, parameter}, AdamWConfig{})
                .Error()
                .Code(),
            ErrorCode::InvalidArgument);
    }

    {
        Variable parameter =
            RequireParameter(MakeTensor<double>({2}, {1.0, 2.0}));
        AdamWConfig config;
        config.learningRate = 0.1;
        config.beta1 = 0.9;
        config.beta2 = 0.999;
        config.epsilon = 1.0e-8;
        config.weightDecay = 0.1;

        Result<AdamWOptimizer> optimizerResult =
            AdamWOptimizer::Create({parameter}, config);
        ALAITAKE_EXPECT_TRUE(optimizerResult.IsOk());
        AdamWOptimizer optimizer = std::move(optimizerResult).Value();
        ALAITAKE_EXPECT_EQ(optimizer.StepCount(), std::size_t{0});
        ALAITAKE_EXPECT_NEAR(optimizer.Config().learningRate, 0.1, 1e-12);

        ALAITAKE_EXPECT_TRUE(
            parameter.AccumulateGradient(MakeTensor<double>({2}, {2.0, -4.0}))
                .IsOk());
        ALAITAKE_EXPECT_TRUE(optimizer.Step().IsOk());
        ALAITAKE_EXPECT_EQ(optimizer.StepCount(), std::size_t{1});
        EXPECT_TENSOR_NEAR(parameter.Value(), 1e-7, 0.89, 2.08);
    }

    {
        Variable parameter =
            RequireParameter(MakeTensor<double>({2}, {0.5, -1.0}));
        AdamWConfig config;
        config.learningRate = 0.05;
        config.beta1 = 0.9;
        config.beta2 = 0.999;
        config.epsilon = 1.0e-8;
        config.weightDecay = 0.01;

        Result<AdamWOptimizer> optimizerResult =
            AdamWOptimizer::Create({parameter}, config);
        ALAITAKE_EXPECT_TRUE(optimizerResult.IsOk());
        AdamWOptimizer optimizer = std::move(optimizerResult).Value();

        const double stepsGradients[3][2] = {
            {1.0, -2.0},
            {-0.5, 3.0},
            {2.0, 0.25},
        };
        double expected[2] = {0.5, -1.0};
        double firstMoment[2] = {0.0, 0.0};
        double secondMoment[2] = {0.0, 0.0};

        for (std::size_t step = 0; step < 3; ++step) {
            const double gradient0 = stepsGradients[step][0];
            const double gradient1 = stepsGradients[step][1];
            const double gradients[2] = {gradient0, gradient1};
            ALAITAKE_EXPECT_TRUE(parameter
                                     .AccumulateGradient(MakeTensor<double>(
                                         {2}, {gradient0, gradient1}))
                                     .IsOk());
            ALAITAKE_EXPECT_TRUE(optimizer.Step().IsOk());

            const double biasCorrection1 =
                1.0 - std::pow(config.beta1, static_cast<double>(step + 1));
            const double biasCorrection2 =
                1.0 - std::pow(config.beta2, static_cast<double>(step + 1));
            for (std::size_t index = 0; index < 2; ++index) {
                firstMoment[index] = config.beta1 * firstMoment[index] +
                                     (1.0 - config.beta1) * gradients[index];
                secondMoment[index] =
                    config.beta2 * secondMoment[index] +
                    (1.0 - config.beta2) * gradients[index] * gradients[index];
                const double correctedFirst =
                    firstMoment[index] / biasCorrection1;
                const double correctedSecond =
                    secondMoment[index] / biasCorrection2;
                const double adaptive =
                    correctedFirst /
                    (std::sqrt(correctedSecond) + config.epsilon);
                const double decayed =
                    expected[index] *
                    (1.0 - config.learningRate * config.weightDecay);
                expected[index] =
                    decayed - config.learningRate * adaptive;
            }
            ALAITAKE_EXPECT_NEAR(parameter.Value().Data<double>()[0],
                                 expected[0], 1e-10);
            ALAITAKE_EXPECT_NEAR(parameter.Value().Data<double>()[1],
                                 expected[1], 1e-10);
            ALAITAKE_EXPECT_EQ(optimizer.StepCount(), step + 1);
            parameter.ZeroGradient();
        }
    }

    {
        Variable updated =
            RequireParameter(MakeTensor<double>({1}, {1.0}));
        Variable idle =
            RequireParameter(MakeTensor<double>({1}, {2.0}));
        AdamWConfig config;
        config.learningRate = 0.1;
        config.weightDecay = 0.0;
        Result<AdamWOptimizer> optimizerResult =
            AdamWOptimizer::Create({updated, idle}, config);
        ALAITAKE_EXPECT_TRUE(optimizerResult.IsOk());
        AdamWOptimizer optimizer = std::move(optimizerResult).Value();

        ALAITAKE_EXPECT_TRUE(
            updated.AccumulateGradient(MakeTensor<double>({1}, {1.0})).IsOk());
        ALAITAKE_EXPECT_TRUE(optimizer.Step().IsOk());
        ALAITAKE_EXPECT_EQ(optimizer.StepCount(), std::size_t{1});
        ALAITAKE_EXPECT_FALSE(idle.HasGradient());
        ALAITAKE_EXPECT_NEAR(idle.Value().Data<double>()[0], 2.0, 1e-12);
        ALAITAKE_EXPECT_NEAR(updated.Value().Data<double>()[0], 0.9, 1e-7);

        optimizer.ZeroGradients();
        ALAITAKE_EXPECT_FALSE(updated.HasGradient());
        const double idleBefore = idle.Value().Data<double>()[0];
        ALAITAKE_EXPECT_TRUE(optimizer.Step().IsOk());
        ALAITAKE_EXPECT_EQ(optimizer.StepCount(), std::size_t{1});
        ALAITAKE_EXPECT_NEAR(idle.Value().Data<double>()[0], idleBefore, 1e-12);

        const Status invalidRate = optimizer.SetLearningRate(-0.1);
        ALAITAKE_EXPECT_FALSE(invalidRate.IsOk());
        ALAITAKE_EXPECT_EQ(invalidRate.Code(), ErrorCode::InvalidArgument);
        ALAITAKE_EXPECT_TRUE(optimizer.SetLearningRate(0.2).IsOk());
        ALAITAKE_EXPECT_NEAR(optimizer.Config().learningRate, 0.2, 1e-12);

        ALAITAKE_EXPECT_TRUE(
            idle.AccumulateGradient(MakeTensor<double>({1}, {1.0})).IsOk());
        ALAITAKE_EXPECT_TRUE(optimizer.Step().IsOk());
        ALAITAKE_EXPECT_EQ(optimizer.StepCount(), std::size_t{2});
        ALAITAKE_EXPECT_NEAR(idle.Value().Data<double>()[0], 1.8, 1e-7);
    }

    {
        Variable first =
            RequireParameter(MakeTensor<float>({1}, {1.0F}));
        Variable second =
            RequireParameter(MakeTensor<float>({1}, {1.0F}));
        AdamWConfig config;
        config.learningRate = 0.1;
        config.weightDecay = 0.0;
        Result<AdamWOptimizer> firstOptimizer =
            AdamWOptimizer::Create({first}, config);
        Result<AdamWOptimizer> secondOptimizer =
            AdamWOptimizer::Create({second}, config);
        ALAITAKE_EXPECT_TRUE(firstOptimizer.IsOk());
        ALAITAKE_EXPECT_TRUE(secondOptimizer.IsOk());
        AdamWOptimizer optimizerA = std::move(firstOptimizer).Value();
        AdamWOptimizer optimizerB = std::move(secondOptimizer).Value();

        for (std::size_t step = 0; step < 4; ++step) {
            const float gradient = step % 2 == 0 ? 1.0F : -0.5F;
            ALAITAKE_EXPECT_TRUE(
                first.AccumulateGradient(MakeTensor<float>({1}, {gradient}))
                    .IsOk());
            ALAITAKE_EXPECT_TRUE(
                second.AccumulateGradient(MakeTensor<float>({1}, {gradient}))
                    .IsOk());
            ALAITAKE_EXPECT_TRUE(optimizerA.Step().IsOk());
            ALAITAKE_EXPECT_TRUE(optimizerB.Step().IsOk());
            optimizerA.ZeroGradients();
            optimizerB.ZeroGradients();
            ALAITAKE_EXPECT_EQ(first.Value().Data<float>()[0],
                               second.Value().Data<float>()[0]);
        }
    }

    {
        Variable parameter =
            RequireParameter(MakeTensor<double>({2}, {1.0, 2.0}));
        AdamWConfig config;
        config.learningRate = 0.1;
        config.weightDecay = 0.0;
        Result<AdamWOptimizer> optimizerResult =
            AdamWOptimizer::Create({parameter}, config);
        ALAITAKE_EXPECT_TRUE(optimizerResult.IsOk());
        AdamWOptimizer optimizer = std::move(optimizerResult).Value();
        ALAITAKE_EXPECT_TRUE(
            parameter.AccumulateGradient(MakeTensor<double>({2}, {1.0, 2.0}))
                .IsOk());
        Tensor* gradient = parameter.MutableGradient();
        ALAITAKE_EXPECT_TRUE(gradient != nullptr);
        *gradient = MakeTensor<double>({1}, {1.0});
        const Status mismatchStatus = optimizer.Step();
        ALAITAKE_EXPECT_FALSE(mismatchStatus.IsOk());
        ALAITAKE_EXPECT_EQ(mismatchStatus.Code(), ErrorCode::InvalidArgument);
        ALAITAKE_EXPECT_EQ(optimizer.StepCount(), std::size_t{0});
        EXPECT_TENSOR_NEAR(parameter.Value(), 1e-12, 1.0, 2.0);
    }
}

ALAITAKE_TEST_CASE(GradientClippingScalesGlobalNorm) {
    {
        Variable first =
            RequireParameter(MakeTensor<double>({2}, {1.0, 2.0}));
        Variable second =
            RequireParameter(MakeTensor<double>({1}, {3.0}));
        ALAITAKE_EXPECT_TRUE(
            first.AccumulateGradient(MakeTensor<double>({2}, {3.0, 4.0})).IsOk());
        ALAITAKE_EXPECT_TRUE(
            second.AccumulateGradient(MakeTensor<double>({1}, {12.0})).IsOk());

        std::vector<Variable> parameters{first, second};
        Result<GradientClipInfo> info =
            ClipGradientsByGlobalNorm(parameters, 6.5);
        ALAITAKE_EXPECT_TRUE(info.IsOk());
        ALAITAKE_EXPECT_NEAR(info.Value().totalNorm, 13.0, 1e-10);
        ALAITAKE_EXPECT_NEAR(info.Value().scale, 0.5, 1e-12);
        ALAITAKE_EXPECT_TRUE(info.Value().clipped);
        EXPECT_TENSOR_NEAR(first.Gradient(), 1e-10, 1.5, 2.0);
        EXPECT_TENSOR_NEAR(second.Gradient(), 1e-10, 6.0);
    }

    {
        Variable first =
            RequireParameter(MakeTensor<double>({2}, {1.0, 2.0}));
        Variable second =
            RequireParameter(MakeTensor<double>({1}, {3.0}));
        ALAITAKE_EXPECT_TRUE(
            first.AccumulateGradient(MakeTensor<double>({2}, {3.0, 4.0})).IsOk());
        ALAITAKE_EXPECT_TRUE(
            second.AccumulateGradient(MakeTensor<double>({1}, {12.0})).IsOk());
        std::vector<Variable> parameters{first, second};

        Result<GradientClipInfo> info =
            ClipGradientsByGlobalNorm(parameters, 13.0);
        ALAITAKE_EXPECT_TRUE(info.IsOk());
        ALAITAKE_EXPECT_FALSE(info.Value().clipped);
        ALAITAKE_EXPECT_NEAR(info.Value().scale, 1.0, 1e-12);
        EXPECT_TENSOR_NEAR(first.Gradient(), 1e-10, 3.0, 4.0);
        EXPECT_TENSOR_NEAR(second.Gradient(), 1e-10, 12.0);

        info = ClipGradientsByGlobalNorm(parameters, 20.0);
        ALAITAKE_EXPECT_TRUE(info.IsOk());
        ALAITAKE_EXPECT_FALSE(info.Value().clipped);
        EXPECT_TENSOR_NEAR(first.Gradient(), 1e-10, 3.0, 4.0);
        EXPECT_TENSOR_NEAR(second.Gradient(), 1e-10, 12.0);
    }

    {
        Variable first =
            RequireParameter(MakeTensor<double>({2}, {1.0, 2.0}));
        Variable second =
            RequireParameter(MakeTensor<double>({1}, {3.0}));
        ALAITAKE_EXPECT_TRUE(
            first.AccumulateGradient(MakeTensor<double>({2}, {0.0, 0.0})).IsOk());
        ALAITAKE_EXPECT_TRUE(
            second.AccumulateGradient(MakeTensor<double>({1}, {3.0})).IsOk());
        std::vector<Variable> parameters{first, second};

        Result<GradientClipInfo> info =
            ClipGradientsByGlobalNorm(parameters, 1.0);
        ALAITAKE_EXPECT_TRUE(info.IsOk());
        ALAITAKE_EXPECT_NEAR(info.Value().totalNorm, 3.0, 1e-12);
        ALAITAKE_EXPECT_TRUE(info.Value().clipped);
        EXPECT_TENSOR_NEAR(first.Gradient(), 1e-12, 0.0, 0.0);
        EXPECT_TENSOR_NEAR(second.Gradient(), 1e-12, 1.0);
    }

    {
        Variable parameter =
            RequireParameter(MakeTensor<float>({2}, {1.0F, 2.0F}));
        ALAITAKE_EXPECT_TRUE(parameter
                                 .AccumulateGradient(
                                     MakeTensor<float>({2}, {3.0F, 4.0F}))
                                 .IsOk());
        std::vector<Variable> parameters{parameter};
        Result<GradientClipInfo> info =
            ClipGradientsByGlobalNorm(parameters, 2.5);
        ALAITAKE_EXPECT_TRUE(info.IsOk());
        ALAITAKE_EXPECT_TRUE(info.Value().clipped);
        ALAITAKE_EXPECT_NEAR(info.Value().totalNorm, 5.0, 1e-6);
        EXPECT_TENSOR_NEAR(parameter.Gradient(), 1e-6, 1.5, 2.0);
    }

    {
        Variable withGradient =
            RequireParameter(MakeTensor<double>({1}, {1.0}));
        Variable withoutGradient =
            RequireParameter(MakeTensor<double>({1}, {2.0}));
        ALAITAKE_EXPECT_TRUE(withGradient
                                 .AccumulateGradient(
                                     MakeTensor<double>({1}, {10.0}))
                                 .IsOk());
        std::vector<Variable> parameters{withGradient, withoutGradient};
        Result<GradientClipInfo> info =
            ClipGradientsByGlobalNorm(parameters, 5.0);
        ALAITAKE_EXPECT_TRUE(info.IsOk());
        ALAITAKE_EXPECT_TRUE(info.Value().clipped);
        EXPECT_TENSOR_NEAR(withGradient.Gradient(), 1e-12, 5.0);
        ALAITAKE_EXPECT_FALSE(withoutGradient.HasGradient());
    }

    {
        Variable parameter =
            RequireParameter(MakeTensor<double>({1}, {1.0}));
        ALAITAKE_EXPECT_TRUE(parameter
                                 .AccumulateGradient(
                                     MakeTensor<double>({1}, {10.0}))
                                 .IsOk());
        std::vector<Variable> parameters{parameter};

        const Result<GradientClipInfo> zeroNorm =
            ClipGradientsByGlobalNorm(parameters, 0.0);
        ALAITAKE_EXPECT_FALSE(zeroNorm.IsOk());
        ALAITAKE_EXPECT_EQ(zeroNorm.Error().Code(), ErrorCode::InvalidArgument);

        const Result<GradientClipInfo> negativeNorm =
            ClipGradientsByGlobalNorm(parameters, -1.0);
        ALAITAKE_EXPECT_FALSE(negativeNorm.IsOk());
        ALAITAKE_EXPECT_EQ(negativeNorm.Error().Code(),
                           ErrorCode::InvalidArgument);

        const Result<GradientClipInfo> nanNorm =
            ClipGradientsByGlobalNorm(
                parameters, std::numeric_limits<double>::quiet_NaN());
        ALAITAKE_EXPECT_FALSE(nanNorm.IsOk());
        ALAITAKE_EXPECT_EQ(nanNorm.Error().Code(), ErrorCode::InvalidArgument);

        const Result<GradientClipInfo> infiniteNorm =
            ClipGradientsByGlobalNorm(
                parameters, std::numeric_limits<double>::infinity());
        ALAITAKE_EXPECT_FALSE(infiniteNorm.IsOk());
        ALAITAKE_EXPECT_EQ(infiniteNorm.Error().Code(), ErrorCode::InvalidArgument);

        EXPECT_TENSOR_NEAR(parameter.Gradient(), 1e-12, 10.0);
    }
}

ALAITAKE_TEST_CASE(LearningRateSchedulerProducesExpectedRates) {
    {
        const Result<LearningRateScheduler> zeroWarmup =
            LearningRateScheduler::Create(
                LearningRateScheduleConfig{0.0, 0.0, 0, 10});
        ALAITAKE_EXPECT_FALSE(zeroWarmup.IsOk());
        ALAITAKE_EXPECT_EQ(zeroWarmup.Error().Code(), ErrorCode::InvalidArgument);

        const Result<LearningRateScheduler> badMinimum =
            LearningRateScheduler::Create(
                LearningRateScheduleConfig{1.0, -0.1, 0, 10});
        ALAITAKE_EXPECT_FALSE(badMinimum.IsOk());
        ALAITAKE_EXPECT_EQ(badMinimum.Error().Code(), ErrorCode::InvalidArgument);

        const Result<LearningRateScheduler> highMinimum =
            LearningRateScheduler::Create(
                LearningRateScheduleConfig{1.0, 1.5, 0, 10});
        ALAITAKE_EXPECT_FALSE(highMinimum.IsOk());
        ALAITAKE_EXPECT_EQ(highMinimum.Error().Code(), ErrorCode::InvalidArgument);

        const Result<LearningRateScheduler> zeroTotal =
            LearningRateScheduler::Create(
                LearningRateScheduleConfig{1.0, 0.0, 0, 0});
        ALAITAKE_EXPECT_FALSE(zeroTotal.IsOk());
        ALAITAKE_EXPECT_EQ(zeroTotal.Error().Code(), ErrorCode::InvalidArgument);

        const Result<LearningRateScheduler> badWarmup =
            LearningRateScheduler::Create(
                LearningRateScheduleConfig{1.0, 0.0, 10, 10});
        ALAITAKE_EXPECT_FALSE(badWarmup.IsOk());
        ALAITAKE_EXPECT_EQ(badWarmup.Error().Code(), ErrorCode::InvalidArgument);

        const Result<LearningRateScheduler> nanRate =
            LearningRateScheduler::Create(LearningRateScheduleConfig{
                std::numeric_limits<double>::quiet_NaN(), 0.0, 0, 10});
        ALAITAKE_EXPECT_FALSE(nanRate.IsOk());
        ALAITAKE_EXPECT_EQ(nanRate.Error().Code(), ErrorCode::InvalidArgument);
    }

    {
        const LearningRateScheduleConfig config{1.0, 0.1, 2, 6};
        const Result<LearningRateScheduler> schedulerResult =
            LearningRateScheduler::Create(config);
        ALAITAKE_EXPECT_TRUE(schedulerResult.IsOk());
        const LearningRateScheduler& scheduler = schedulerResult.Value();

        ALAITAKE_EXPECT_NEAR(scheduler.LearningRateAt(0), 0.5, 1e-12);
        ALAITAKE_EXPECT_NEAR(scheduler.LearningRateAt(1), 1.0, 1e-12);
        ALAITAKE_EXPECT_NEAR(scheduler.LearningRateAt(2), 1.0, 1e-12);
        ALAITAKE_EXPECT_NEAR(scheduler.LearningRateAt(4), 0.55, 1e-12);
        ALAITAKE_EXPECT_NEAR(scheduler.LearningRateAt(5),
                             0.1 + 0.9 * 0.5 * (1.0 + std::cos(3.0 * 3.14159265358979323846 / 4.0)),
                             1e-12);
        ALAITAKE_EXPECT_NEAR(scheduler.LearningRateAt(6), 0.1, 1e-12);
        ALAITAKE_EXPECT_NEAR(scheduler.LearningRateAt(100), 0.1, 1e-12);
        ALAITAKE_EXPECT_NEAR(scheduler.Config().initialLearningRate, 1.0, 1e-12);
    }

    {
        const LearningRateScheduleConfig config{0.01, 0.001, 0, 10};
        const Result<LearningRateScheduler> schedulerResult =
            LearningRateScheduler::Create(config);
        ALAITAKE_EXPECT_TRUE(schedulerResult.IsOk());
        const LearningRateScheduler& scheduler = schedulerResult.Value();

        ALAITAKE_EXPECT_NEAR(scheduler.LearningRateAt(0), 0.01, 1e-12);
        ALAITAKE_EXPECT_NEAR(scheduler.LearningRateAt(5), 0.0055, 1e-12);
        ALAITAKE_EXPECT_NEAR(scheduler.LearningRateAt(10), 0.001, 1e-12);

        double previous = scheduler.LearningRateAt(0);
        for (std::size_t step = 1; step <= 10; ++step) {
            const double current = scheduler.LearningRateAt(step);
            ALAITAKE_EXPECT_TRUE(current <= previous + 1e-12);
            previous = current;
        }
    }
}

ALAITAKE_TEST_CASE(SmallLinearModelTrainsDeterministically) {
    const LinearTrainingOutcome first = RunLinearRegressionTraining();
    const LinearTrainingOutcome second = RunLinearRegressionTraining();

    ALAITAKE_EXPECT_EQ(first.optimizerSteps, std::size_t{200});
    ALAITAKE_EXPECT_TRUE(first.initialLoss > 0.0);
    ALAITAKE_EXPECT_NEAR(first.finalLoss, 0.0, 1e-5);
    ALAITAKE_EXPECT_TRUE(first.finalLoss < first.initialLoss * 1.0e-3);
    ALAITAKE_EXPECT_NEAR(first.weight0, 1.5, 1e-2);
    ALAITAKE_EXPECT_NEAR(first.weight1, -2.0, 1e-2);

    ALAITAKE_EXPECT_EQ(second.initialLoss, first.initialLoss);
    ALAITAKE_EXPECT_EQ(second.finalLoss, first.finalLoss);
    ALAITAKE_EXPECT_EQ(second.weight0, first.weight0);
    ALAITAKE_EXPECT_EQ(second.weight1, first.weight1);
}
