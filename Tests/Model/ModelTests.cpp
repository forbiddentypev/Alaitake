#include "Core/Numerical/DataType.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Numerical/TensorShape.h"
#include "Core/Result.h"
#include "Core/Status.h"
#include "Model/AlaitakeModel.h"
#include "Model/Embeddings/PositionalEmbeddings.h"
#include "Model/Embeddings/TokenEmbeddings.h"
#include "Model/ModelConfig.h"
#include "Model/ModelFactory.h"
#include "Model/Output/Logits.h"
#include "Model/Output/OutputProjection.h"
#include "Model/Output/Probability.h"
#include "Model/Parameters/Biases/Bias.h"
#include "Model/Parameters/Initialization/ParameterInitializer.h"
#include "Model/Parameters/Weights/Weight.h"
#include "Model/Transformer/Attention/MultiHeadAttention.h"
#include "Model/Transformer/Attention/SelfAttention.h"
#include "Model/Transformer/FeedForward/FeedForward.h"
#include "Model/Transformer/Normalization/LayerNormalization.h"
#include "Model/Transformer/Residual/ResidualConnection.h"
#include "Model/Transformer/TransformerBlock/TransformerBlock.h"
#include "Model/Transformer/TransformerStack/TransformerStack.h"
#include "Tests/TestHarness.h"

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
T RequireResult(alaitake::Result<T> result) {
    if (!result) {
        throw std::runtime_error("Test setup failed: " +
                                 result.Error().ToString());
    }
    return std::move(result).Value();
}

void RequireOk(const alaitake::Status& status) {
    if (!status) {
        throw std::runtime_error("Test setup failed: " +
                                 status.ToString());
    }
}

template <typename T>
alaitake::Tensor MakeTensor(
    std::initializer_list<std::size_t> dimensions,
    std::initializer_list<T> values) {
    const alaitake::Result<alaitake::TensorShape> shapeResult =
        alaitake::TensorShape::Create(dimensions);
    if (!shapeResult) {
        throw std::runtime_error("Test setup failed: " +
                                 shapeResult.Error().ToString());
    }
    alaitake::Result<alaitake::Tensor> tensorResult =
        alaitake::Tensor::Zeros(alaitake::DataTypeOf<T>(),
                                shapeResult.Value());
    if (!tensorResult) {
        throw std::runtime_error("Test setup failed: " +
                                 tensorResult.Error().ToString());
    }
    alaitake::Tensor tensor = std::move(tensorResult).Value();
    if (tensor.NumElements() != values.size()) {
        throw std::runtime_error(
            "Test setup failed: tensor element count mismatch");
    }
    T* data = tensor.Data<T>();
    std::size_t index = 0;
    for (const T value : values) {
        data[index] = value;
        ++index;
    }
    return tensor;
}

template <typename T>
void SetTensorValues(alaitake::Tensor& tensor,
                     std::initializer_list<T> values) {
    if (tensor.NumElements() != values.size()) {
        throw std::runtime_error(
            "Test setup failed: tensor value count mismatch");
    }
    T* data = tensor.Data<T>();
    if (data == nullptr) {
        throw std::runtime_error(
            "Test setup failed: tensor data type mismatch");
    }
    std::size_t index = 0;
    for (const T value : values) {
        data[index] = value;
        ++index;
    }
}

template <typename T>
void ExpectFailure(const alaitake::Result<T>& result,
                   alaitake::ErrorCode expectedCode) {
    ALAITAKE_EXPECT_FALSE(result.IsOk());
    if (!result.IsOk()) {
        ALAITAKE_EXPECT_EQ(result.Error().Code(), expectedCode);
    }
}

template <typename Component>
std::vector<alaitake::Tensor*> RequireMutableParameters(
    Component& component,
    std::size_t expectedCount) {
    std::vector<alaitake::Tensor*> parameters =
        component.MutableParameterTensors();
    if (parameters.size() != expectedCount) {
        throw std::runtime_error(
            "Test setup failed: unexpected parameter tensor count");
    }
    return parameters;
}

alaitake::ModelConfig Float32GeluConfig() {
    alaitake::ModelConfig config;
    config.vocabularySize = 16;
    config.embeddingDimension = 8;
    config.transformerLayers = 2;
    config.attentionHeadCount = 2;
    config.feedForwardDimension = 16;
    config.contextLength = 6;
    config.layerNormEpsilon = 1.0e-5;
    config.initializationStandardDeviation = 0.05;
    config.dataType = alaitake::DataType::Float32;
    config.positionalEncoding =
        alaitake::PositionalEncodingType::LearnedAbsolute;
    config.feedForwardActivation = alaitake::ActivationType::Gelu;
    return config;
}

alaitake::ModelConfig Float64ReluConfig() {
    alaitake::ModelConfig config;
    config.vocabularySize = 11;
    config.embeddingDimension = 12;
    config.transformerLayers = 1;
    config.attentionHeadCount = 3;
    config.feedForwardDimension = 20;
    config.contextLength = 5;
    config.layerNormEpsilon = 1.0e-4;
    config.initializationStandardDeviation = 0.07;
    config.dataType = alaitake::DataType::Float64;
    config.positionalEncoding =
        alaitake::PositionalEncodingType::LearnedAbsolute;
    config.feedForwardActivation = alaitake::ActivationType::Relu;
    return config;
}

std::size_t ExpectedBlockParameterCount(
    const alaitake::ModelConfig& config) {
    const std::size_t dimension = config.embeddingDimension;
    const std::size_t feedForward = config.feedForwardDimension;
    return std::size_t{4} * dimension * dimension +
           std::size_t{2} * dimension * feedForward +
           std::size_t{9} * dimension + feedForward;
}

std::size_t ExpectedModelParameterCount(
    const alaitake::ModelConfig& config) {
    return std::size_t{2} * config.vocabularySize *
               config.embeddingDimension +
           config.contextLength * config.embeddingDimension +
           config.transformerLayers *
               ExpectedBlockParameterCount(config) +
           std::size_t{2} * config.embeddingDimension +
           config.vocabularySize;
}

bool AllFinite(const alaitake::Tensor& tensor) {
    if (tensor.Type() == alaitake::DataType::Float32) {
        const float* data = tensor.Data<float>();
        for (std::size_t index = 0; index < tensor.NumElements();
             ++index) {
            if (!std::isfinite(data[index])) {
                return false;
            }
        }
        return true;
    }
    if (tensor.Type() == alaitake::DataType::Float64) {
        const double* data = tensor.Data<double>();
        for (std::size_t index = 0; index < tensor.NumElements();
             ++index) {
            if (!std::isfinite(data[index])) {
                return false;
            }
        }
        return true;
    }
    return false;
}

bool SameTensorExactly(const alaitake::Tensor& left,
                       const alaitake::Tensor& right) {
    if (left.Type() != right.Type() ||
        left.Shape() != right.Shape()) {
        return false;
    }
    if (left.Type() == alaitake::DataType::Float32) {
        const float* leftData = left.Data<float>();
        const float* rightData = right.Data<float>();
        for (std::size_t index = 0; index < left.NumElements();
             ++index) {
            if (leftData[index] != rightData[index]) {
                return false;
            }
        }
        return true;
    }
    if (left.Type() == alaitake::DataType::Float64) {
        const double* leftData = left.Data<double>();
        const double* rightData = right.Data<double>();
        for (std::size_t index = 0; index < left.NumElements();
             ++index) {
            if (leftData[index] != rightData[index]) {
                return false;
            }
        }
        return true;
    }
    return false;
}

bool SameParametersExactly(const alaitake::AlaitakeModel& left,
                           const alaitake::AlaitakeModel& right) {
    const std::vector<const alaitake::Tensor*> leftParameters =
        left.ParameterTensors();
    const std::vector<const alaitake::Tensor*> rightParameters =
        right.ParameterTensors();
    if (leftParameters.size() != rightParameters.size()) {
        return false;
    }
    for (std::size_t index = 0; index < leftParameters.size();
         ++index) {
        if (!SameTensorExactly(*leftParameters[index],
                               *rightParameters[index])) {
            return false;
        }
    }
    return true;
}

template <typename T>
double MaxAbsDifferenceTyped(const alaitake::Tensor& left,
                             const alaitake::Tensor& right) {
    const T* leftData = left.Data<T>();
    const T* rightData = right.Data<T>();
    double maximum = 0.0;
    for (std::size_t index = 0; index < left.NumElements(); ++index) {
        const double difference = std::fabs(
            static_cast<double>(leftData[index]) -
            static_cast<double>(rightData[index]));
        if (difference > maximum) {
            maximum = difference;
        }
    }
    return maximum;
}

double MaxAbsDifference(const alaitake::Tensor& left,
                        const alaitake::Tensor& right) {
    if (left.Type() != right.Type() ||
        left.Shape() != right.Shape()) {
        return std::numeric_limits<double>::infinity();
    }
    if (left.Type() == alaitake::DataType::Float32) {
        return MaxAbsDifferenceTyped<float>(left, right);
    }
    if (left.Type() == alaitake::DataType::Float64) {
        return MaxAbsDifferenceTyped<double>(left, right);
    }
    return std::numeric_limits<double>::infinity();
}

template <typename T>
double MaxAbsPrefixDifferenceTyped(const alaitake::Tensor& left,
                                   const alaitake::Tensor& right,
                                   std::size_t prefixLength) {
    const std::size_t batchSize = left.Shape().Dimension(0);
    const std::size_t leftSequence = left.Shape().Dimension(1);
    const std::size_t rightSequence = right.Shape().Dimension(1);
    const std::size_t vocabularySize = left.Shape().Dimension(2);
    const T* leftData = left.Data<T>();
    const T* rightData = right.Data<T>();
    double maximum = 0.0;
    for (std::size_t batch = 0; batch < batchSize; ++batch) {
        for (std::size_t position = 0; position < prefixLength;
             ++position) {
            for (std::size_t token = 0; token < vocabularySize;
                 ++token) {
                const std::size_t leftIndex =
                    (batch * leftSequence + position) * vocabularySize +
                    token;
                const std::size_t rightIndex =
                    (batch * rightSequence + position) *
                        vocabularySize +
                    token;
                const double difference = std::fabs(
                    static_cast<double>(leftData[leftIndex]) -
                    static_cast<double>(rightData[rightIndex]));
                if (difference > maximum) {
                    maximum = difference;
                }
            }
        }
    }
    return maximum;
}

double MaxAbsPrefixDifference(const alaitake::Tensor& left,
                              const alaitake::Tensor& right,
                              std::size_t prefixLength) {
    if (left.Type() != right.Type() || left.Shape().Rank() != 3U ||
        right.Shape().Rank() != 3U) {
        return std::numeric_limits<double>::infinity();
    }
    if (left.Shape().Dimension(0) != right.Shape().Dimension(0) ||
        left.Shape().Dimension(2) != right.Shape().Dimension(2) ||
        prefixLength > left.Shape().Dimension(1) ||
        prefixLength > right.Shape().Dimension(1)) {
        return std::numeric_limits<double>::infinity();
    }
    if (left.Type() == alaitake::DataType::Float32) {
        return MaxAbsPrefixDifferenceTyped<float>(left, right,
                                                   prefixLength);
    }
    if (left.Type() == alaitake::DataType::Float64) {
        return MaxAbsPrefixDifferenceTyped<double>(left, right,
                                                    prefixLength);
    }
    return std::numeric_limits<double>::infinity();
}

void ExpectValidProbabilities(const alaitake::Logits& logits,
                              double tolerance) {
    alaitake::Result<alaitake::Tensor> probabilitiesResult =
        logits.Probabilities();
    ALAITAKE_EXPECT_TRUE(probabilitiesResult.IsOk());
    if (!probabilitiesResult) {
        return;
    }
    const alaitake::Tensor& probabilities =
        probabilitiesResult.Value();
    ALAITAKE_EXPECT_EQ(probabilities.NumElements(),
                       logits.NumElements());
    const std::size_t rowLength = logits.VocabularySize();
    const std::size_t rowCount =
        logits.BatchSize() * logits.SequenceLength();
    double maximumError = 0.0;
    bool valuesInRange = true;
    for (std::size_t row = 0; row < rowCount; ++row) {
        double sum = 0.0;
        for (std::size_t column = 0; column < rowLength; ++column) {
            const std::size_t index = row * rowLength + column;
            double value = 0.0;
            if (probabilities.Type() == alaitake::DataType::Float32) {
                value = static_cast<double>(
                    probabilities.Data<float>()[index]);
            } else if (probabilities.Type() ==
                       alaitake::DataType::Float64) {
                value = probabilities.Data<double>()[index];
            } else {
                valuesInRange = false;
                continue;
            }
            if (!std::isfinite(value) || value < 0.0 ||
                value > 1.0) {
                valuesInRange = false;
            }
            sum += value;
        }
        const double error = std::fabs(sum - 1.0);
        if (error > maximumError) {
            maximumError = error;
        }
    }
    ALAITAKE_EXPECT_TRUE(valuesInRange);
    ALAITAKE_EXPECT_NEAR(maximumError, 0.0, tolerance);
}

alaitake::Tensor MakeZeroTensor(
    alaitake::DataType type,
    std::initializer_list<std::size_t> dimensions) {
    const alaitake::Result<alaitake::TensorShape> shapeResult =
        alaitake::TensorShape::Create(dimensions);
    if (!shapeResult) {
        throw std::runtime_error("Test setup failed: " +
                                 shapeResult.Error().ToString());
    }
    return RequireResult(
        alaitake::Tensor::Zeros(type, shapeResult.Value()));
}

alaitake::Tensor MakePatternTensor(
    std::initializer_list<std::size_t> dimensions) {
    const alaitake::Result<alaitake::TensorShape> shapeResult =
        alaitake::TensorShape::Create(dimensions);
    if (!shapeResult) {
        throw std::runtime_error("Test setup failed: " +
                                 shapeResult.Error().ToString());
    }
    alaitake::Result<alaitake::Tensor> tensorResult =
        alaitake::Tensor::Zeros(alaitake::DataType::Float32,
                                shapeResult.Value());
    if (!tensorResult) {
        throw std::runtime_error("Test setup failed: " +
                                 tensorResult.Error().ToString());
    }
    alaitake::Tensor tensor = std::move(tensorResult).Value();
    float* data = tensor.Data<float>();
    for (std::size_t index = 0; index < tensor.NumElements();
         ++index) {
        data[index] =
            static_cast<float>(static_cast<int>(index % 17U) - 8) /
            10.0F;
    }
    return tensor;
}

}  // namespace

using namespace alaitake;

ALAITAKE_TEST_CASE(ModelConfigValidatesArchitecture) {
    ModelConfig config = Float32GeluConfig();
    RequireOk(config.Validate());
    ALAITAKE_EXPECT_EQ(config.HeadDimension(), std::size_t{4});

    ModelConfig invalid = config;
    invalid.vocabularySize = 0;
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.embeddingDimension = 0;
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.transformerLayers = 0;
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.attentionHeadCount = 0;
    ALAITAKE_EXPECT_EQ(invalid.HeadDimension(), std::size_t{0});
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.attentionHeadCount = 3;
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.feedForwardDimension = 0;
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.contextLength = 0;
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.layerNormEpsilon = 0.0;
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.layerNormEpsilon =
        std::numeric_limits<double>::quiet_NaN();
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.initializationStandardDeviation = -0.01;
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.initializationStandardDeviation =
        std::numeric_limits<double>::infinity();
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.dataType = DataType::Int32;
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.positionalEncoding =
        static_cast<PositionalEncodingType>(99);
    ALAITAKE_EXPECT_FALSE(invalid.Validate());

    invalid = config;
    invalid.feedForwardActivation =
        static_cast<ActivationType>(99);
    ALAITAKE_EXPECT_FALSE(invalid.Validate());
}

ALAITAKE_TEST_CASE(ParameterInitializerIsDeterministicAndValidated) {
    const Result<TensorShape> shapeResult =
        TensorShape::Create(std::initializer_list<std::size_t>{3, 4});
    ALAITAKE_EXPECT_TRUE(shapeResult.IsOk());
    if (!shapeResult) {
        return;
    }
    const TensorShape shape = shapeResult.Value();

    ParameterInitializer first(1234U);
    ParameterInitializer second(1234U);
    ParameterInitializer different(5678U);

    Result<Weight> firstWeight =
        first.CreateNormalWeight(shape, 0.5, DataType::Float32);
    Result<Weight> secondWeight =
        second.CreateNormalWeight(shape, 0.5, DataType::Float32);
    Result<Weight> thirdWeight =
        different.CreateNormalWeight(shape, 0.5, DataType::Float32);
    ALAITAKE_EXPECT_TRUE(firstWeight.IsOk());
    ALAITAKE_EXPECT_TRUE(secondWeight.IsOk());
    ALAITAKE_EXPECT_TRUE(thirdWeight.IsOk());
    if (!firstWeight || !secondWeight || !thirdWeight) {
        return;
    }

    ALAITAKE_EXPECT_EQ(firstWeight.Value().Shape(), shape);
    ALAITAKE_EXPECT_EQ(firstWeight.Value().Type(),
                       DataType::Float32);
    ALAITAKE_EXPECT_EQ(firstWeight.Value().ParameterCount(),
                       std::size_t{12});
    ALAITAKE_EXPECT_TRUE(SameTensorExactly(
        firstWeight.Value().Values(), secondWeight.Value().Values()));
    ALAITAKE_EXPECT_FALSE(SameTensorExactly(
        firstWeight.Value().Values(), thirdWeight.Value().Values()));

    Result<Weight> ones =
        first.CreateOnesWeight(shape, DataType::Float64);
    ALAITAKE_EXPECT_TRUE(ones.IsOk());
    if (ones) {
        const double* values = ones.Value().Values().Data<double>();
        bool allOne = true;
        for (std::size_t index = 0;
             index < ones.Value().ParameterCount(); ++index) {
            if (values[index] != 1.0) {
                allOne = false;
            }
        }
        ALAITAKE_EXPECT_TRUE(allOne);
    }

    const Result<TensorShape> biasShapeResult =
        TensorShape::Create(std::initializer_list<std::size_t>{4});
    ALAITAKE_EXPECT_TRUE(biasShapeResult.IsOk());
    if (!biasShapeResult) {
        return;
    }
    const TensorShape biasShape = biasShapeResult.Value();
    Result<Bias> zeroBias =
        first.CreateZeroBias(biasShape, DataType::Float32);
    ALAITAKE_EXPECT_TRUE(zeroBias.IsOk());
    if (zeroBias) {
        const float* values = zeroBias.Value().Values().Data<float>();
        bool allZero = true;
        for (std::size_t index = 0;
             index < zeroBias.Value().ParameterCount(); ++index) {
            if (values[index] != 0.0F) {
                allZero = false;
            }
        }
        ALAITAKE_EXPECT_TRUE(allZero);
    }

    ExpectFailure(first.CreateNormalWeight(shape, -0.1,
                                           DataType::Float32),
                  ErrorCode::InvalidArgument);
    ExpectFailure(
        first.CreateNormalWeight(
            shape, std::numeric_limits<double>::quiet_NaN(),
            DataType::Float32),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        first.CreateNormalWeight(shape, 0.1, DataType::Int32),
        ErrorCode::NotSupported);
    ExpectFailure(
        first.CreateOnesWeight(shape, DataType::Int32),
        ErrorCode::NotSupported);
    ExpectFailure(
        first.CreateZeroBias(biasShape, DataType::Int32),
        ErrorCode::NotSupported);
}

ALAITAKE_TEST_CASE(LayerNormalizationNormalizesAndAppliesAffine) {
    ParameterInitializer initializer(7U);
    Result<LayerNormalization> layerResult =
        LayerNormalization::Create(4, 1.0e-5, DataType::Float32,
                                   initializer);
    ALAITAKE_EXPECT_TRUE(layerResult.IsOk());
    if (!layerResult) {
        return;
    }
    LayerNormalization layer = std::move(layerResult).Value();
    ALAITAKE_EXPECT_EQ(layer.EmbeddingDimension(), std::size_t{4});
    ALAITAKE_EXPECT_EQ(layer.ParameterCount(), std::size_t{8});
    ALAITAKE_EXPECT_EQ(layer.ParameterTensors().size(),
                       std::size_t{2});

    const Tensor input =
        MakeTensor<float>({1, 4}, {1.0F, 2.0F, 3.0F, 4.0F});
    Result<Tensor> normalizedResult = layer.Forward(input);
    ALAITAKE_EXPECT_TRUE(normalizedResult.IsOk());
    if (!normalizedResult) {
        return;
    }
    const double inverseStandardDeviation =
        1.0 / std::sqrt(1.25 + 1.0e-5);
    const float* normalized =
        normalizedResult.Value().Data<float>();
    ALAITAKE_EXPECT_NEAR(normalized[0], -1.5 * inverseStandardDeviation,
                         1.0e-5);
    ALAITAKE_EXPECT_NEAR(normalized[1], -0.5 * inverseStandardDeviation,
                         1.0e-5);
    ALAITAKE_EXPECT_NEAR(normalized[2], 0.5 * inverseStandardDeviation,
                         1.0e-5);
    ALAITAKE_EXPECT_NEAR(normalized[3], 1.5 * inverseStandardDeviation,
                         1.0e-5);

    std::vector<Tensor*> parameters =
        RequireMutableParameters(layer, 2);
    SetTensorValues<float>(*parameters[0],
                           {2.0F, 1.0F, 0.0F, -1.0F});
    SetTensorValues<float>(*parameters[1],
                           {0.5F, -0.5F, 1.0F, 2.0F});
    Result<Tensor> affineResult = layer.Forward(input);
    ALAITAKE_EXPECT_TRUE(affineResult.IsOk());
    if (!affineResult) {
        return;
    }
    const float* affine = affineResult.Value().Data<float>();
    ALAITAKE_EXPECT_NEAR(
        affine[0], normalized[0] * 2.0 + 0.5, 1.0e-5);
    ALAITAKE_EXPECT_NEAR(
        affine[1], normalized[1] * 1.0 - 0.5, 1.0e-5);
    ALAITAKE_EXPECT_NEAR(
        affine[2], normalized[2] * 0.0 + 1.0, 1.0e-5);
    ALAITAKE_EXPECT_NEAR(
        affine[3], normalized[3] * -1.0 + 2.0, 1.0e-5);

    ExpectFailure(
        layer.Forward(MakeTensor<std::int32_t>({1, 4},
                                               {1, 2, 3, 4})),
        ErrorCode::NotSupported);
    ExpectFailure(
        layer.Forward(MakeTensor<double>({1, 4},
                                         {1.0, 2.0, 3.0, 4.0})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        layer.Forward(MakeTensor<float>({3}, {1.0F, 2.0F, 3.0F})),
        ErrorCode::InvalidArgument);
    ExpectFailure(layer.Forward(MakeTensor<float>({}, {1.0F})),
                  ErrorCode::InvalidArgument);
}

ALAITAKE_TEST_CASE(TokenAndPositionalEmbeddingsLookupExactly) {
    ParameterInitializer initializer(11U);
    Result<TokenEmbeddings> tokenEmbeddingsResult =
        TokenEmbeddings::Create(4, 2, DataType::Float32, 0.5,
                                initializer);
    ALAITAKE_EXPECT_TRUE(tokenEmbeddingsResult.IsOk());
    if (!tokenEmbeddingsResult) {
        return;
    }
    TokenEmbeddings tokenEmbeddings =
        std::move(tokenEmbeddingsResult).Value();
    ALAITAKE_EXPECT_EQ(tokenEmbeddings.VocabularySize(),
                       std::size_t{4});
    ALAITAKE_EXPECT_EQ(tokenEmbeddings.EmbeddingDimension(),
                       std::size_t{2});
    ALAITAKE_EXPECT_EQ(tokenEmbeddings.ParameterCount(),
                       std::size_t{8});
    std::vector<Tensor*> tokenParameters =
        RequireMutableParameters(tokenEmbeddings, 1);
    SetTensorValues<float>(*tokenParameters[0],
                           {0.0F, 0.0F, 1.0F, 10.0F, 2.0F,
                            20.0F, 3.0F, 30.0F});

    const Tensor ids = MakeTensor<std::int32_t>(
        {2, 2}, {2, 0, 3, 1});
    Result<Tensor> lookupResult =
        tokenEmbeddings.Forward(ids);
    ALAITAKE_EXPECT_TRUE(lookupResult.IsOk());
    if (!lookupResult) {
        return;
    }
    ALAITAKE_EXPECT_EQ(lookupResult.Value().Shape(),
                       MakeTensor<float>({2, 2, 2},
                                         {0.0F, 0.0F, 0.0F, 0.0F, 0.0F,
                                          0.0F, 0.0F, 0.0F})
                           .Shape());
    const float* lookup = lookupResult.Value().Data<float>();
    const float expectedLookup[] = {2.0F, 20.0F, 0.0F, 0.0F,
                                    3.0F, 30.0F, 1.0F, 10.0F};
    for (std::size_t index = 0; index < 8U; ++index) {
        ALAITAKE_EXPECT_NEAR(lookup[index], expectedLookup[index],
                             1.0e-7);
    }

    const Tensor int64Ids =
        MakeTensor<std::int64_t>({1, 2}, {3, 1});
    Result<Tensor> int64Result =
        tokenEmbeddings.Forward(int64Ids);
    ALAITAKE_EXPECT_TRUE(int64Result.IsOk());
    if (int64Result) {
        const float* values = int64Result.Value().Data<float>();
        ALAITAKE_EXPECT_NEAR(values[0], 3.0F, 1.0e-7);
        ALAITAKE_EXPECT_NEAR(values[1], 30.0F, 1.0e-7);
        ALAITAKE_EXPECT_NEAR(values[2], 1.0F, 1.0e-7);
        ALAITAKE_EXPECT_NEAR(values[3], 10.0F, 1.0e-7);
    }
    ExpectFailure(tokenEmbeddings.Forward(
                      MakeTensor<std::int32_t>({1, 1}, {4})),
                  ErrorCode::OutOfRange);
    ExpectFailure(tokenEmbeddings.Forward(
                      MakeTensor<std::int32_t>({1, 1}, {-1})),
                  ErrorCode::OutOfRange);
    ExpectFailure(
        tokenEmbeddings.Forward(
            MakeTensor<float>({1, 1}, {1.0F})),
        ErrorCode::NotSupported);
    ExpectFailure(tokenEmbeddings.Forward(
                      MakeTensor<std::int32_t>({1, 1, 1}, {1})),
                  ErrorCode::InvalidArgument);

    ParameterInitializer positionalInitializer(13U);
    Result<PositionalEmbeddings> positionalResult =
        PositionalEmbeddings::Create(4, 2, DataType::Float32, 0.5,
                                     positionalInitializer);
    ALAITAKE_EXPECT_TRUE(positionalResult.IsOk());
    if (!positionalResult) {
        return;
    }
    PositionalEmbeddings positional =
        std::move(positionalResult).Value();
    ALAITAKE_EXPECT_EQ(positional.ContextLength(),
                       std::size_t{4});
    ALAITAKE_EXPECT_EQ(positional.EmbeddingDimension(),
                       std::size_t{2});
    ALAITAKE_EXPECT_EQ(positional.ParameterCount(),
                       std::size_t{8});
    std::vector<Tensor*> positionalParameters =
        RequireMutableParameters(positional, 1);
    SetTensorValues<float>(*positionalParameters[0],
                           {0.0F, 0.0F, 1.0F, 2.0F, 2.0F, 4.0F,
                            3.0F, 6.0F});

    const Tensor tokenValues = MakeTensor<float>(
        {1, 3, 2}, {10.0F, 20.0F, 30.0F, 40.0F, 50.0F, 60.0F});
    Result<Tensor> positionedResult =
        positional.Apply(tokenValues);
    ALAITAKE_EXPECT_TRUE(positionedResult.IsOk());
    if (!positionedResult) {
        return;
    }
    const float* positioned =
        positionedResult.Value().Data<float>();
    const float expectedPositioned[] = {10.0F, 20.0F, 31.0F,
                                        42.0F, 52.0F, 64.0F};
    for (std::size_t index = 0; index < 6U; ++index) {
        ALAITAKE_EXPECT_NEAR(positioned[index],
                             expectedPositioned[index], 1.0e-7);
    }

    ExpectFailure(
        positional.Apply(
            MakeTensor<float>({1, 2, 3}, {0.0F, 0.0F, 0.0F, 0.0F,
                                          0.0F, 0.0F})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        positional.Apply(
            MakeTensor<float>({1, 5, 2},
                              {0.0F, 0.0F, 0.0F, 0.0F, 0.0F,
                               0.0F, 0.0F, 0.0F, 0.0F, 0.0F})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        positional.Apply(
            MakeTensor<double>({1, 1, 2}, {0.0, 0.0})),
        ErrorCode::InvalidArgument);
}

ALAITAKE_TEST_CASE(SelfAttentionIsCausalAndScaled) {
    const Tensor query =
        MakeTensor<float>({1, 3, 1}, {1.0F, 1.0F, 1.0F});
    const Tensor key =
        MakeTensor<float>({1, 3, 1}, {0.0F, 0.0F, 100.0F});
    const Tensor value =
        MakeTensor<float>({1, 3, 1}, {1.0F, 2.0F, 4.0F});
    Result<Tensor> causalResult =
        SelfAttention::Forward(query, key, value, 1);
    ALAITAKE_EXPECT_TRUE(causalResult.IsOk());
    if (!causalResult) {
        return;
    }
    const float* causal = causalResult.Value().Data<float>();
    ALAITAKE_EXPECT_NEAR(causal[0], 1.0F, 1.0e-7);
    ALAITAKE_EXPECT_NEAR(causal[1], 1.5F, 1.0e-7);
    ALAITAKE_EXPECT_NEAR(causal[2], 4.0F, 1.0e-5);

    const Tensor scaledQuery =
        MakeTensor<float>({1, 2, 2}, {1.0F, 0.0F, 1.0F, 0.0F});
    const Tensor scaledKey =
        MakeTensor<float>({1, 2, 2}, {1.0F, 0.0F, 0.0F, 0.0F});
    const Tensor scaledValue =
        MakeTensor<float>({1, 2, 2}, {1.0F, 0.0F, 0.0F, 10.0F});
    Result<Tensor> scaledResult =
        SelfAttention::Forward(scaledQuery, scaledKey, scaledValue,
                               1);
    ALAITAKE_EXPECT_TRUE(scaledResult.IsOk());
    if (!scaledResult) {
        return;
    }
    const double positiveWeight =
        std::exp(1.0 / std::sqrt(2.0));
    const double firstWeight = positiveWeight / (positiveWeight + 1.0);
    const double secondWeight = 1.0 / (positiveWeight + 1.0);
    const float* scaled = scaledResult.Value().Data<float>();
    ALAITAKE_EXPECT_NEAR(scaled[0], 1.0F, 1.0e-6);
    ALAITAKE_EXPECT_NEAR(scaled[1], 0.0F, 1.0e-7);
    ALAITAKE_EXPECT_NEAR(scaled[2], firstWeight, 1.0e-6);
    ALAITAKE_EXPECT_NEAR(scaled[3], secondWeight * 10.0, 1.0e-6);

    ExpectFailure(
        SelfAttention::Forward(query, key, value, 0),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        SelfAttention::Forward(
            MakeTensor<float>({1, 1, 3},
                              {1.0F, 2.0F, 3.0F}),
            MakeTensor<float>({1, 1, 3},
                              {1.0F, 2.0F, 3.0F}),
            MakeTensor<float>({1, 1, 3},
                              {1.0F, 2.0F, 3.0F}),
            2),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        SelfAttention::Forward(
            query, key,
            MakeTensor<float>({1, 2, 1}, {1.0F, 2.0F}), 1),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        SelfAttention::Forward(
            MakeTensor<float>({1, 1, 0}, {}),
            MakeTensor<float>({1, 1, 0}, {}),
            MakeTensor<float>({1, 1, 0}, {}), 1),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        SelfAttention::Forward(
            MakeTensor<std::int32_t>({1, 1, 1}, {1}),
            MakeTensor<std::int32_t>({1, 1, 1}, {1}),
            MakeTensor<std::int32_t>({1, 1, 1}, {1}), 1),
        ErrorCode::NotSupported);
}

ALAITAKE_TEST_CASE(MultiHeadAttentionAndFeedForwardComputeValues) {
    ParameterInitializer attentionInitializer(17U);
    Result<MultiHeadAttention> attentionResult =
        MultiHeadAttention::Create(4, 2, DataType::Float32, 0.1,
                                   attentionInitializer);
    ALAITAKE_EXPECT_TRUE(attentionResult.IsOk());
    if (attentionResult) {
        MultiHeadAttention attention =
            std::move(attentionResult).Value();
        ALAITAKE_EXPECT_EQ(attention.EmbeddingDimension(),
                           std::size_t{4});
        ALAITAKE_EXPECT_EQ(attention.HeadCount(), std::size_t{2});
        ALAITAKE_EXPECT_EQ(attention.ParameterCount(),
                           std::size_t{80});
        ALAITAKE_EXPECT_EQ(attention.ParameterTensors().size(),
                           std::size_t{8});
        Result<Tensor> output = attention.Forward(
            MakePatternTensor({2, 3, 4}));
        ALAITAKE_EXPECT_TRUE(output.IsOk());
        if (output) {
            ALAITAKE_EXPECT_EQ(output.Value().Shape(),
                               MakePatternTensor({2, 3, 4}).Shape());
            ALAITAKE_EXPECT_TRUE(AllFinite(output.Value()));
        }
        ExpectFailure(
            attention.Forward(
                MakeTensor<double>({1, 1, 4},
                                   {0.0, 0.0, 0.0, 0.0})),
            ErrorCode::InvalidArgument);
        ExpectFailure(
            attention.Forward(
                MakeTensor<float>({1, 1, 3},
                                  {0.0F, 0.0F, 0.0F})),
            ErrorCode::InvalidArgument);
        ExpectFailure(
            attention.Forward(
                MakeTensor<float>({1, 0, 4}, {})),
            ErrorCode::InvalidArgument);
        ExpectFailure(
            attention.Forward(
                MakeTensor<std::int32_t>({1, 1, 4}, {0, 0, 0, 0})),
            ErrorCode::NotSupported);
    }

    ParameterInitializer invalidInitializer(19U);
    ExpectFailure(
        MultiHeadAttention::Create(4, 3, DataType::Float32, 0.1,
                                   invalidInitializer),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        MultiHeadAttention::Create(0, 1, DataType::Float32, 0.1,
                                   invalidInitializer),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        MultiHeadAttention::Create(4, 2, DataType::Int32, 0.1,
                                   invalidInitializer),
        ErrorCode::NotSupported);
    ExpectFailure(
        MultiHeadAttention::Create(4, 2, DataType::Float32, -0.1,
                                   invalidInitializer),
        ErrorCode::InvalidArgument);

    ParameterInitializer feedForwardInitializer(23U);
    Result<FeedForward> feedForwardResult =
        FeedForward::Create(2, 3, ActivationType::Relu,
                            DataType::Float64, 0.1,
                            feedForwardInitializer);
    ALAITAKE_EXPECT_TRUE(feedForwardResult.IsOk());
    if (!feedForwardResult) {
        return;
    }
    FeedForward feedForward =
        std::move(feedForwardResult).Value();
    ALAITAKE_EXPECT_EQ(feedForward.EmbeddingDimension(),
                       std::size_t{2});
    ALAITAKE_EXPECT_EQ(feedForward.FeedForwardDimension(),
                       std::size_t{3});
    ALAITAKE_EXPECT_EQ(feedForward.Activation(),
                       ActivationType::Relu);
    ALAITAKE_EXPECT_EQ(feedForward.ParameterCount(),
                       std::size_t{17});
    std::vector<Tensor*> parameters =
        RequireMutableParameters(feedForward, 4);
    SetTensorValues<double>(*parameters[0],
                            {1.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    SetTensorValues<double>(*parameters[1], {-1.0, 0.0, 0.0});
    SetTensorValues<double>(*parameters[2],
                            {0.0, 2.0, 0.0, 0.0, 0.0, 0.0});
    SetTensorValues<double>(*parameters[3], {0.0, 0.5});

    const Tensor input =
        MakeTensor<double>({1, 2, 2}, {2.0, 5.0, 0.0, 5.0});
    Result<Tensor> output = feedForward.Forward(input);
    ALAITAKE_EXPECT_TRUE(output.IsOk());
    if (!output) {
        return;
    }
    ALAITAKE_EXPECT_EQ(output.Value().Shape(), input.Shape());
    const double* values = output.Value().Data<double>();
    ALAITAKE_EXPECT_NEAR(values[0], 0.0, 1.0e-12);
    ALAITAKE_EXPECT_NEAR(values[1], 2.5, 1.0e-12);
    ALAITAKE_EXPECT_NEAR(values[2], 0.0, 1.0e-12);
    ALAITAKE_EXPECT_NEAR(values[3], 0.5, 1.0e-12);

    ParameterInitializer geluInitializer(29U);
    Result<FeedForward> geluResult =
        FeedForward::Create(1, 1, ActivationType::Gelu,
                            DataType::Float32, 0.1,
                            geluInitializer);
    ALAITAKE_EXPECT_TRUE(geluResult.IsOk());
    if (geluResult) {
        FeedForward gelu = std::move(geluResult).Value();
        std::vector<Tensor*> geluParameters =
            RequireMutableParameters(gelu, 4);
        SetTensorValues<float>(*geluParameters[0], {1.0F});
        SetTensorValues<float>(*geluParameters[1], {0.0F});
        SetTensorValues<float>(*geluParameters[2], {1.0F});
        SetTensorValues<float>(*geluParameters[3], {0.0F});
        Result<Tensor> geluOutput = gelu.Forward(
            MakeTensor<float>({1, 1, 1}, {0.5F}));
        ALAITAKE_EXPECT_TRUE(geluOutput.IsOk());
        if (geluOutput) {
            const double expected =
                0.5 * 0.5 * (1.0 +
                             std::erf(0.5 / std::sqrt(2.0)));
            ALAITAKE_EXPECT_NEAR(
                geluOutput.Value().Data<float>()[0], expected,
                1.0e-6);
        }
    }

    ExpectFailure(
        FeedForward::Create(2, 0, ActivationType::Relu,
                            DataType::Float32, 0.1,
                            invalidInitializer),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        FeedForward::Create(2, 3,
                            static_cast<ActivationType>(99),
                            DataType::Float32, 0.1,
                            invalidInitializer),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        FeedForward::Create(2, 3, ActivationType::Gelu,
                            DataType::Int32, 0.1,
                            invalidInitializer),
        ErrorCode::NotSupported);
    ExpectFailure(
        feedForward.Forward(
            MakeTensor<float>({1, 1, 2}, {0.0F, 0.0F})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        feedForward.Forward(
            MakeTensor<double>({1, 1, 3}, {0.0, 0.0, 0.0})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        feedForward.Forward(
            MakeTensor<std::int32_t>({1, 1, 2}, {0, 0})),
        ErrorCode::NotSupported);
    ExpectFailure(
        feedForward.Forward(
            MakeZeroTensor(DataType::Float64, {1, 0, 2})),
        ErrorCode::InvalidArgument);
}

ALAITAKE_TEST_CASE(TransformerBlockAndStackComposeLayers) {
    const Tensor residualLeft =
        MakeTensor<float>({1, 2}, {1.0F, 2.0F});
    const Tensor residualRight =
        MakeTensor<float>({1, 2}, {10.0F, 20.0F});
    Result<Tensor> residualResult =
        ResidualConnection::Apply(residualLeft, residualRight);
    ALAITAKE_EXPECT_TRUE(residualResult.IsOk());
    if (residualResult) {
        const float* residual =
            residualResult.Value().Data<float>();
        ALAITAKE_EXPECT_NEAR(residual[0], 11.0F, 1.0e-7);
        ALAITAKE_EXPECT_NEAR(residual[1], 22.0F, 1.0e-7);
    }
    ExpectFailure(
        ResidualConnection::Apply(
            residualLeft,
            MakeTensor<float>({2, 1}, {1.0F, 2.0F})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        ResidualConnection::Apply(
            residualLeft,
            MakeTensor<std::int32_t>({1, 2}, {1, 2})),
        ErrorCode::NotSupported);

    ModelConfig config = Float32GeluConfig();
    ParameterInitializer blockInitializer(31U);
    Result<TransformerBlock> blockResult =
        TransformerBlock::Create(config, blockInitializer);
    ALAITAKE_EXPECT_TRUE(blockResult.IsOk());
    if (!blockResult) {
        return;
    }
    TransformerBlock block = std::move(blockResult).Value();
    ALAITAKE_EXPECT_EQ(block.EmbeddingDimension(),
                       std::size_t{8});
    ALAITAKE_EXPECT_EQ(block.ParameterCount(),
                       ExpectedBlockParameterCount(config));
    ALAITAKE_EXPECT_EQ(block.ParameterTensors().size(),
                       std::size_t{16});

    const Tensor input = MakePatternTensor({2, 3, 8});
    Result<Tensor> blockOutput = block.Forward(input);
    ALAITAKE_EXPECT_TRUE(blockOutput.IsOk());
    if (blockOutput) {
        ALAITAKE_EXPECT_EQ(blockOutput.Value().Shape(),
                           input.Shape());
        ALAITAKE_EXPECT_TRUE(AllFinite(blockOutput.Value()));
    }
    ExpectFailure(
        block.Forward(
            MakeZeroTensor(DataType::Float64, {1, 2, 8})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        block.Forward(MakeZeroTensor(DataType::Float32, {1, 2, 7})),
        ErrorCode::InvalidArgument);

    ParameterInitializer stackInitializer(37U);
    Result<TransformerStack> stackResult =
        TransformerStack::Create(config, stackInitializer);
    ALAITAKE_EXPECT_TRUE(stackResult.IsOk());
    if (!stackResult) {
        return;
    }
    TransformerStack stack = std::move(stackResult).Value();
    ALAITAKE_EXPECT_EQ(stack.LayerCount(), std::size_t{2});
    ALAITAKE_EXPECT_EQ(stack.ParameterCount(),
                       std::size_t{2} *
                           ExpectedBlockParameterCount(config));
    ALAITAKE_EXPECT_EQ(stack.ParameterTensors().size(),
                       std::size_t{32});

    Result<Tensor> firstOutput = stack.Forward(input);
    Result<Tensor> secondOutput = stack.Forward(input);
    ALAITAKE_EXPECT_TRUE(firstOutput.IsOk());
    ALAITAKE_EXPECT_TRUE(secondOutput.IsOk());
    if (firstOutput && secondOutput) {
        ALAITAKE_EXPECT_EQ(firstOutput.Value().Shape(),
                           input.Shape());
        ALAITAKE_EXPECT_TRUE(AllFinite(firstOutput.Value()));
        ALAITAKE_EXPECT_TRUE(SameTensorExactly(
            firstOutput.Value(), secondOutput.Value()));
    }
    ExpectFailure(
        stack.Forward(MakeTensor<std::int32_t>({1, 1, 8},
                                              {0, 0, 0, 0, 0, 0, 0,
                                               0})),
        ErrorCode::NotSupported);
    ExpectFailure(
        stack.Forward(MakeTensor<float>({1, 2}, {0.0F, 0.0F})),
        ErrorCode::InvalidArgument);

    ModelConfig invalidConfig = config;
    invalidConfig.embeddingDimension = 0;
    ParameterInitializer invalidInitializer(41U);
    ExpectFailure(
        TransformerBlock::Create(invalidConfig,
                                 invalidInitializer),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        TransformerStack::Create(invalidConfig,
                                 invalidInitializer),
        ErrorCode::InvalidArgument);
}

ALAITAKE_TEST_CASE(OutputProjectionLogitsAndProbabilities) {
    ParameterInitializer initializer(43U);
    Result<OutputProjection> projectionResult =
        OutputProjection::Create(3, 2, DataType::Float32, 0.2,
                                 initializer);
    ALAITAKE_EXPECT_TRUE(projectionResult.IsOk());
    if (!projectionResult) {
        return;
    }
    OutputProjection projection =
        std::move(projectionResult).Value();
    ALAITAKE_EXPECT_EQ(projection.VocabularySize(),
                       std::size_t{3});
    ALAITAKE_EXPECT_EQ(projection.EmbeddingDimension(),
                       std::size_t{2});
    ALAITAKE_EXPECT_EQ(projection.ParameterCount(),
                       std::size_t{9});
    std::vector<Tensor*> parameters =
        RequireMutableParameters(projection, 2);
    SetTensorValues<float>(*parameters[0],
                           {1.0F, 0.0F, -1.0F, 0.0F, 1.0F, 0.0F});
    SetTensorValues<float>(*parameters[1],
                           {0.5F, -0.5F, 1.0F});

    const Tensor hidden =
        MakeTensor<float>({1, 2, 2}, {2.0F, 3.0F, -1.0F, 4.0F});
    Result<Logits> logitsResult = projection.Forward(hidden);
    ALAITAKE_EXPECT_TRUE(logitsResult.IsOk());
    if (!logitsResult) {
        return;
    }
    Logits logits = std::move(logitsResult).Value();
    ALAITAKE_EXPECT_EQ(logits.BatchSize(), std::size_t{1});
    ALAITAKE_EXPECT_EQ(logits.SequenceLength(), std::size_t{2});
    ALAITAKE_EXPECT_EQ(logits.VocabularySize(), std::size_t{3});
    ALAITAKE_EXPECT_EQ(logits.Type(), DataType::Float32);
    const float* values = logits.Values().Data<float>();
    const float expected[] = {2.5F, 2.5F, -1.0F,
                              -0.5F, 3.5F, 2.0F};
    for (std::size_t index = 0; index < 6U; ++index) {
        ALAITAKE_EXPECT_NEAR(values[index], expected[index],
                             1.0e-6);
    }

    Result<Tensor> probabilitiesResult = logits.Probabilities();
    ALAITAKE_EXPECT_TRUE(probabilitiesResult.IsOk());
    if (probabilitiesResult) {
        Result<Tensor> directResult =
            ComputeSoftmaxProbabilities(logits.Values());
        ALAITAKE_EXPECT_TRUE(directResult.IsOk());
        if (directResult) {
            ALAITAKE_EXPECT_TRUE(SameTensorExactly(
                probabilitiesResult.Value(), directResult.Value()));
        }
    }
    ExpectValidProbabilities(logits, 1.0e-5);

    ExpectFailure(
        projection.Forward(
            MakeTensor<double>({1, 1, 2}, {0.0, 0.0})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        projection.Forward(
            MakeTensor<float>({1, 1, 3}, {0.0F, 0.0F, 0.0F})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        projection.Forward(MakeTensor<float>({1, 2}, {0.0F, 0.0F})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        projection.Forward(MakeTensor<std::int32_t>({1, 1, 2},
                                                    {0, 0})),
        ErrorCode::NotSupported);

    ExpectFailure(
        OutputProjection::Create(0, 2, DataType::Float32, 0.1,
                                 initializer),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        Logits::Create(MakeTensor<std::int32_t>({1, 1, 2}, {0, 0})),
        ErrorCode::NotSupported);
    ExpectFailure(
        Logits::Create(MakeTensor<float>({1, 2}, {0.0F, 0.0F})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        Logits::Create(MakeTensor<float>({1, 0, 2}, {})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        ComputeSoftmaxProbabilities(
            MakeTensor<float>({1, 2}, {0.0F, 0.0F})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        ComputeSoftmaxProbabilities(
            MakeTensor<std::int32_t>({1, 1, 2}, {0, 0})),
        ErrorCode::NotSupported);
}

ALAITAKE_TEST_CASE(ModelFactoryCreatesDeterministicModelsAndCounts) {
    const ModelConfig config = Float32GeluConfig();
    Result<AlaitakeModel> firstResult =
        ModelFactory::Create(config, 101U);
    Result<AlaitakeModel> secondResult =
        ModelFactory::Create(config, 101U);
    Result<AlaitakeModel> differentResult =
        ModelFactory::Create(config, 202U);
    ALAITAKE_EXPECT_TRUE(firstResult.IsOk());
    ALAITAKE_EXPECT_TRUE(secondResult.IsOk());
    ALAITAKE_EXPECT_TRUE(differentResult.IsOk());
    if (!firstResult || !secondResult || !differentResult) {
        return;
    }

    AlaitakeModel first = std::move(firstResult).Value();
    AlaitakeModel second = std::move(secondResult).Value();
    AlaitakeModel different = std::move(differentResult).Value();

    ALAITAKE_EXPECT_EQ(first.Configuration().vocabularySize,
                       config.vocabularySize);
    ALAITAKE_EXPECT_EQ(first.Configuration().embeddingDimension,
                       config.embeddingDimension);
    ALAITAKE_EXPECT_EQ(first.Configuration().transformerLayers,
                       config.transformerLayers);
    ALAITAKE_EXPECT_EQ(first.Type(), DataType::Float32);
    ALAITAKE_EXPECT_EQ(first.ParameterCount(),
                       ExpectedModelParameterCount(config));
    ALAITAKE_EXPECT_EQ(first.ParameterTensors().size(),
                       std::size_t{6} +
                           std::size_t{16} *
                               config.transformerLayers);
    ALAITAKE_EXPECT_TRUE(SameParametersExactly(first, second));
    ALAITAKE_EXPECT_FALSE(SameParametersExactly(first, different));

    for (const Tensor* parameter : first.ParameterTensors()) {
        ALAITAKE_EXPECT_EQ(parameter->Type(), DataType::Float32);
        ALAITAKE_EXPECT_TRUE(parameter->NumElements() > 0U);
        ALAITAKE_EXPECT_TRUE(AllFinite(*parameter));
    }

    const ModelConfig secondConfig = Float64ReluConfig();
    Result<AlaitakeModel> secondConfigResult =
        ModelFactory::Create(secondConfig, 101U);
    ALAITAKE_EXPECT_TRUE(secondConfigResult.IsOk());
    if (secondConfigResult) {
        const AlaitakeModel& model = secondConfigResult.Value();
        ALAITAKE_EXPECT_EQ(model.Type(), DataType::Float64);
        ALAITAKE_EXPECT_EQ(model.ParameterCount(),
                           ExpectedModelParameterCount(secondConfig));
        ALAITAKE_EXPECT_EQ(model.ParameterTensors().size(),
                           std::size_t{6} +
                               std::size_t{16} *
                                   secondConfig.transformerLayers);
        for (const Tensor* parameter : model.ParameterTensors()) {
            ALAITAKE_EXPECT_EQ(parameter->Type(),
                               DataType::Float64);
        }
    }

    ModelConfig invalid = config;
    invalid.embeddingDimension = 0;
    ExpectFailure(ModelFactory::Create(invalid, 303U),
                  ErrorCode::InvalidArgument);
}

ALAITAKE_TEST_CASE(ModelForwardCoversConfigurationsAndSequences) {
    const ModelConfig float32Config = Float32GeluConfig();
    Result<AlaitakeModel> float32ModelResult =
        ModelFactory::Create(float32Config, 51U);
    ALAITAKE_EXPECT_TRUE(float32ModelResult.IsOk());
    if (!float32ModelResult) {
        return;
    }
    AlaitakeModel float32Model =
        std::move(float32ModelResult).Value();

    const std::initializer_list<std::size_t> lengths = {1, 4, 6};
    for (const std::size_t length : lengths) {
        std::vector<std::int32_t> tokenValues;
        tokenValues.reserve(length);
        for (std::size_t position = 0; position < length;
             ++position) {
            tokenValues.push_back(
                static_cast<std::int32_t>(
                    (position * 3U + 1U) %
                    float32Config.vocabularySize));
        }
        Result<TensorShape> shapeResult = TensorShape::Create(
            std::initializer_list<std::size_t>{1, length});
        if (!shapeResult) {
            return;
        }
        Result<Tensor> tokenTensor = Tensor::Zeros(
            DataType::Int32, shapeResult.Value());
        if (!tokenTensor) {
            return;
        }
        Tensor ids = std::move(tokenTensor).Value();
        std::int32_t* idData = ids.Data<std::int32_t>();
        for (std::size_t position = 0; position < length;
             ++position) {
            idData[position] = tokenValues[position];
        }

        Result<Logits> logitsResult = float32Model.Forward(ids);
        ALAITAKE_EXPECT_TRUE(logitsResult.IsOk());
        if (!logitsResult) {
            continue;
        }
        const Logits& logits = logitsResult.Value();
        ALAITAKE_EXPECT_EQ(logits.BatchSize(), std::size_t{1});
        ALAITAKE_EXPECT_EQ(logits.SequenceLength(), length);
        ALAITAKE_EXPECT_EQ(logits.VocabularySize(),
                           float32Config.vocabularySize);
        ALAITAKE_EXPECT_TRUE(AllFinite(logits.Values()));
        ExpectValidProbabilities(logits, 1.0e-5);
    }

    const Tensor batchedIds =
        MakeTensor<std::int32_t>({2, 3}, {1, 2, 3, 4, 5, 0});
    Result<Logits> batchedResult =
        float32Model.Forward(batchedIds);
    ALAITAKE_EXPECT_TRUE(batchedResult.IsOk());
    if (batchedResult) {
        ALAITAKE_EXPECT_EQ(batchedResult.Value().BatchSize(),
                           std::size_t{2});
        ALAITAKE_EXPECT_EQ(batchedResult.Value().SequenceLength(),
                           std::size_t{3});
        ExpectValidProbabilities(batchedResult.Value(), 1.0e-5);

        Result<Logits> firstRowResult =
            float32Model.Forward(
                MakeTensor<std::int32_t>({1, 3}, {1, 2, 3}));
        Result<Logits> secondRowResult =
            float32Model.Forward(
                MakeTensor<std::int32_t>({1, 3}, {4, 5, 0}));
        ALAITAKE_EXPECT_TRUE(firstRowResult.IsOk());
        ALAITAKE_EXPECT_TRUE(secondRowResult.IsOk());
        if (firstRowResult && secondRowResult) {
            const float* batched =
                batchedResult.Value().Values().Data<float>();
            const float* firstRow =
                firstRowResult.Value().Values().Data<float>();
            const float* secondRow =
                secondRowResult.Value().Values().Data<float>();
            const std::size_t rowSize =
                3U * float32Config.vocabularySize;
            bool matchesSingleRows = true;
            for (std::size_t index = 0; index < rowSize;
                 ++index) {
                if (std::fabs(
                        static_cast<double>(batched[index]) -
                        static_cast<double>(firstRow[index])) >
                        1.0e-5) {
                    matchesSingleRows = false;
                }
                if (std::fabs(
                        static_cast<double>(
                            batched[rowSize + index]) -
                        static_cast<double>(secondRow[index])) >
                    1.0e-5) {
                    matchesSingleRows = false;
                }
            }
            ALAITAKE_EXPECT_TRUE(matchesSingleRows);
        }
    }

    Result<Logits> int64Result = float32Model.Forward(
        MakeTensor<std::int64_t>({1, 2}, {3, 4}));
    ALAITAKE_EXPECT_TRUE(int64Result.IsOk());
    if (int64Result) {
        ALAITAKE_EXPECT_EQ(int64Result.Value().SequenceLength(),
                           std::size_t{2});
    }

    const ModelConfig float64Config = Float64ReluConfig();
    Result<AlaitakeModel> float64ModelResult =
        ModelFactory::Create(float64Config, 61U);
    ALAITAKE_EXPECT_TRUE(float64ModelResult.IsOk());
    if (!float64ModelResult) {
        return;
    }
    AlaitakeModel float64Model =
        std::move(float64ModelResult).Value();
    const Tensor maxLengthIds = MakeTensor<std::int32_t>(
        {1, 5}, {1, 2, 3, 4, 5});
    Result<Logits> float64Logits =
        float64Model.Forward(maxLengthIds);
    ALAITAKE_EXPECT_TRUE(float64Logits.IsOk());
    if (float64Logits) {
        const Logits& logits = float64Logits.Value();
        ALAITAKE_EXPECT_EQ(logits.Type(), DataType::Float64);
        ALAITAKE_EXPECT_EQ(logits.SequenceLength(), std::size_t{5});
        ALAITAKE_EXPECT_EQ(logits.VocabularySize(),
                           float64Config.vocabularySize);
        ALAITAKE_EXPECT_TRUE(AllFinite(logits.Values()));
        ExpectValidProbabilities(logits, 1.0e-12);
    }
}

ALAITAKE_TEST_CASE(ModelForwardIsCausal) {
    const ModelConfig config = Float64ReluConfig();
    Result<AlaitakeModel> modelResult =
        ModelFactory::Create(config, 71U);
    ALAITAKE_EXPECT_TRUE(modelResult.IsOk());
    if (!modelResult) {
        return;
    }
    AlaitakeModel model = std::move(modelResult).Value();

    const Tensor baseIds =
        MakeTensor<std::int32_t>({1, 4}, {1, 2, 3, 4});
    const Tensor differentLastIds =
        MakeTensor<std::int32_t>({1, 4}, {1, 2, 3, 5});
    const Tensor prefixIds =
        MakeTensor<std::int32_t>({1, 3}, {1, 2, 3});
    const Tensor differentFirstIds =
        MakeTensor<std::int32_t>({1, 4}, {6, 2, 3, 4});

    Result<Logits> baseResult = model.Forward(baseIds);
    Result<Logits> differentLastResult =
        model.Forward(differentLastIds);
    Result<Logits> prefixResult = model.Forward(prefixIds);
    Result<Logits> differentFirstResult =
        model.Forward(differentFirstIds);
    ALAITAKE_EXPECT_TRUE(baseResult.IsOk());
    ALAITAKE_EXPECT_TRUE(differentLastResult.IsOk());
    ALAITAKE_EXPECT_TRUE(prefixResult.IsOk());
    ALAITAKE_EXPECT_TRUE(differentFirstResult.IsOk());
    if (!baseResult || !differentLastResult || !prefixResult ||
        !differentFirstResult) {
        return;
    }

    ALAITAKE_EXPECT_NEAR(
        MaxAbsPrefixDifference(baseResult.Value().Values(),
                               differentLastResult.Value().Values(),
                               3U),
        0.0, 1.0e-12);
    ALAITAKE_EXPECT_NEAR(
        MaxAbsPrefixDifference(baseResult.Value().Values(),
                               prefixResult.Value().Values(), 3U),
        0.0, 1.0e-12);
    ALAITAKE_EXPECT_TRUE(
        MaxAbsDifference(baseResult.Value().Values(),
                         differentFirstResult.Value().Values()) >
        1.0e-12);
}

ALAITAKE_TEST_CASE(ModelForwardRejectsInvalidInputs) {
    const ModelConfig config = Float32GeluConfig();
    Result<AlaitakeModel> modelResult =
        ModelFactory::Create(config, 73U);
    ALAITAKE_EXPECT_TRUE(modelResult.IsOk());
    if (!modelResult) {
        return;
    }
    AlaitakeModel model = std::move(modelResult).Value();

    ExpectFailure(
        model.Forward(MakeTensor<float>({1, 1}, {1.0F})),
        ErrorCode::NotSupported);
    ExpectFailure(
        model.Forward(MakeTensor<std::int32_t>({1}, {1})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        model.Forward(MakeTensor<std::int32_t>({1, 1, 1}, {1})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        model.Forward(MakeTensor<std::int32_t>({0, 2}, {})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        model.Forward(MakeTensor<std::int32_t>({2, 0}, {})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        model.Forward(MakeTensor<std::int32_t>({1, 7},
                                               {0, 0, 0, 0, 0, 0,
                                                0})),
        ErrorCode::InvalidArgument);
    ExpectFailure(
        model.Forward(
            MakeTensor<std::int32_t>({1, 1}, {16})),
        ErrorCode::OutOfRange);
    ExpectFailure(
        model.Forward(
            MakeTensor<std::int32_t>({1, 1}, {-1})),
        ErrorCode::OutOfRange);
    ExpectFailure(
        model.Forward(
            MakeTensor<std::int64_t>({1, 2}, {0, 16})),
        ErrorCode::OutOfRange);
}
