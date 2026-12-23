#include "Core/Numerical/TensorShape.h"
#include "Model/ModelFactory.h"
#include "Model/Tokenization/Tokenizer.h"
#include "Tests/TestHarness.h"
#include "Training/InstructionTuning/InstructionTrainer.h"
#include "Training/Pretraining/CrossEntropyLoss.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace {

template <typename T>
T Require(alaitake::Result<T> result) {
    if (!result) throw std::runtime_error(result.Error().ToString());
    return std::move(result).Value();
}

}  // namespace

ALAITAKE_TEST_CASE(MaskedCrossEntropyExcludesTargetsAndGradients) {
    auto shape = Require(alaitake::TensorShape::Create({1, 3, 2}));
    auto logits = Require(alaitake::CreateParameter(Require(
        alaitake::Tensor::Zeros(alaitake::DataType::Float64, shape))));
    auto targetShape = Require(alaitake::TensorShape::Create({1, 3}));
    auto targets = Require(alaitake::Tensor::Zeros(alaitake::DataType::Int32, targetShape));
    auto* ids = targets.Data<std::int32_t>();
    ids[0] = alaitake::IgnoredInstructionTarget;
    ids[1] = 1;
    ids[2] = alaitake::IgnoredInstructionTarget;
    auto loss = Require(alaitake::CrossEntropyLoss(logits, targets, alaitake::IgnoredInstructionTarget));
    ALAITAKE_EXPECT_NEAR(loss.Value().Data<double>()[0], std::log(2.0), 1e-12);
    ALAITAKE_EXPECT_TRUE(loss.Backward());
    const auto* gradient = logits.Gradient().Data<double>();
    ALAITAKE_EXPECT_EQ(gradient[0], 0.0);
    ALAITAKE_EXPECT_EQ(gradient[1], 0.0);
    ALAITAKE_EXPECT_NEAR(gradient[2], 0.5, 1e-12);
    ALAITAKE_EXPECT_NEAR(gradient[3], -0.5, 1e-12);
    ALAITAKE_EXPECT_EQ(gradient[4], 0.0);
    ALAITAKE_EXPECT_EQ(gradient[5], 0.0);
    ids[1] = alaitake::IgnoredInstructionTarget;
    ALAITAKE_EXPECT_FALSE(alaitake::CrossEntropyLoss(logits, targets, alaitake::IgnoredInstructionTarget));
    ids[1] = -2;
    ALAITAKE_EXPECT_FALSE(alaitake::CrossEntropyLoss(logits, targets, alaitake::IgnoredInstructionTarget));
}

ALAITAKE_TEST_CASE(InstructionBatchesAndTraining) {
    alaitake::TokenizerTrainingOptions options;
    options.vocabularySize = 260;
    auto tokenizer = Require(alaitake::Tokenizer::TrainByteLevelBpe("test", options));
    auto data = Require(alaitake::InstructionDataset::Create(
        {{"copy", "A", "A"}, {"copy", "longer", "longer"}}, tokenizer, 48));
    ALAITAKE_EXPECT_FALSE(alaitake::InstructionDataset::Create(
        {{"copy", "A", "A"}, {"copy", "A", "B"}}, tokenizer, 48));
    ALAITAKE_EXPECT_FALSE(alaitake::InstructionDataset::Create(
        {{"copy", "A", "A"}}, tokenizer, 2));
    ALAITAKE_EXPECT_FALSE(alaitake::InstructionDataset::Create(
        {{"conversation", "Again?", "A", "Assistant: A"}}, tokenizer, 48));
    const alaitake::InstructionExample turn{
        "conversation", "Again?", "A", "User: A\nAssistant: OK"};
    ALAITAKE_EXPECT_EQ(alaitake::InstructionDataset::FormatPrompt(turn),
                       "User: A\nAssistant: OK\nUser: Again?\nAssistant:");
    ALAITAKE_EXPECT_FALSE(data.Batch({2}));
    auto batch = Require(data.Batch({0, 1}));
    const auto* targets = batch.tokens.targets.Data<std::int32_t>();
    ALAITAKE_EXPECT_EQ(targets[0], alaitake::IgnoredInstructionTarget);
    ALAITAKE_EXPECT_TRUE(batch.activeTargets > 0);

    alaitake::ModelConfig config;
    config.vocabularySize = tokenizer.GetVocabulary().Size();
    config.embeddingDimension = 8;
    config.transformerLayers = 1;
    config.attentionHeadCount = 2;
    config.feedForwardDimension = 16;
    config.contextLength = 48;
    auto model = Require(alaitake::ModelFactory::Create(config, 42));
    auto before = Require(alaitake::EvaluateInstructions(model, data, 2));
    alaitake::TrainingConfig training;
    training.totalSteps = 3;
    training.schedule.totalSteps = 3;
    training.schedule.minimumLearningRate = 0.001;
    auto result = Require(alaitake::TrainInstructions(model, data, training, 2, 42));
    auto after = Require(alaitake::EvaluateInstructions(model, data, 2));
    ALAITAKE_EXPECT_EQ(result.steps, std::size_t{3});
    ALAITAKE_EXPECT_EQ(result.optimizerState.stepCount, std::size_t{3});
    ALAITAKE_EXPECT_TRUE(after.loss < before.loss);
    ALAITAKE_EXPECT_EQ(after.targetTokens, batch.activeTargets);
}
