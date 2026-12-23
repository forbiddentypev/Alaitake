#include "Core/Numerical/DataType.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Numerical/TensorShape.h"
#include "Core/Result.h"
#include "Core/Status.h"
#include "Model/AlaitakeModel.h"
#include "Model/ModelConfig.h"
#include "Model/ModelFactory.h"
#include "Model/Output/Logits.h"
#include "Model/Tokenization/Tokenizer.h"
#include "Tests/TestHarness.h"
#include "Training/Checkpoints/Checkpoint.h"
#include "Training/DataPipeline/DataPipeline.h"
#include "Training/DataPipeline/TextDataset.h"
#include "Training/Gradients/ComputationalGraph.h"
#include "Training/Gradients/GradientCheck.h"
#include "Training/Optimization/AdamW.h"
#include "Training/Pretraining/CrossEntropyLoss.h"
#include "Training/Pretraining/DifferentiableModel.h"
#include "Training/Pretraining/Trainer.h"
#include "Training/Validation/NextTokenEvaluation.h"
#include "Training/Validation/TrainingMetrics.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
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
alaitake::Tensor MakePatternTensor(
    std::initializer_list<std::size_t> dimensions,
    double start,
    double step) {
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
    T* data = tensor.Data<T>();
    for (std::size_t index = 0; index < tensor.NumElements(); ++index) {
        data[index] = static_cast<T>(
            start + step * static_cast<double>(index));
    }
    return tensor;
}

alaitake::Variable RequireParameter(alaitake::Tensor value) {
    return RequireResult(alaitake::CreateParameter(std::move(value)));
}

alaitake::Variable RequireConstant(alaitake::Tensor value) {
    return RequireResult(alaitake::CreateConstant(std::move(value)));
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
    return static_cast<double>(tensor.Data<std::uint8_t>()[index]);
}

void ExpectTensorMatches(const alaitake::Tensor& actual,
                         const alaitake::Tensor& expected,
                         double tolerance,
                         const char* context,
                         const char* file,
                         int line) {
    if (actual.Type() != expected.Type() ||
        !(actual.Shape() == expected.Shape())) {
        alaitake::tests::RecordFailure(
            file, line,
            std::string(context) + ": tensor type or shape mismatch");
        return;
    }
    for (std::size_t index = 0; index < actual.NumElements(); ++index) {
        alaitake::tests::ExpectNear(
            ReadElement(actual, index), ReadElement(expected, index),
            tolerance, std::string(context) + " actual",
            "expected tensor element", file, line);
    }
}

#define EXPECT_TENSORS_NEAR(Actual, Expected, Tolerance, Context)       \
    ExpectTensorMatches((Actual), (Expected), (Tolerance), (Context),   \
                        __FILE__, __LINE__)

template <typename T>
void ExpectResultFailureCode(const alaitake::Result<T>& result,
                             alaitake::ErrorCode expectedCode,
                             const char* expression,
                             const char* file,
                             int line) {
    alaitake::tests::ExpectFalse(result.IsOk(), expression, file, line);
    if (!result.IsOk()) {
        alaitake::tests::ExpectEqual(result.Error().Code(), expectedCode,
                                     expression, "expected error code", file,
                                     line);
    }
}

#define EXPECT_RESULT_CODE(ResultValue, ExpectedCode)                            \
    ExpectResultFailureCode((ResultValue), (ExpectedCode), #ResultValue,        \
                            __FILE__, __LINE__)

class TemporaryFile {
public:
    TemporaryFile(std::string name)
        : mPath((std::filesystem::temp_directory_path() /
                 std::move(name))
                    .string()) {
        Remove();
    }

    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    ~TemporaryFile() {
        Remove();
    }

    const std::string& Path() const noexcept {
        return mPath;
    }

private:
    void Remove() {
        std::error_code error;
        std::filesystem::remove(mPath, error);
    }

    std::string mPath;
};

void WriteFile(const std::string& path, std::string_view content) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        throw std::runtime_error("Test setup failed: unable to write " + path);
    }
    file.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!file) {
        throw std::runtime_error("Test setup failed: unable to write " + path);
    }
}

std::string ReadFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Test setup failed: unable to read " + path);
    }
    std::string content((std::istreambuf_iterator<char>(file)),
                        std::istreambuf_iterator<char>());
    if (!file.eof() && file.fail()) {
        throw std::runtime_error("Test setup failed: unable to read " + path);
    }
    return content;
}

alaitake::DatasetProvenance ValidProvenance() {
    return alaitake::DatasetProvenance{
        "Stage 06 fixture",
        "Self-authored deterministic test documents",
        "CC0-1.0",
        "1",
        "Created for automated training pipeline verification",
    };
}

alaitake::TextDataset MakeTrainingDataset() {
    std::vector<std::string> documents{
        "alaitake learns language from its own data.\n",
        "alaitake learns language from small text batches.\n",
        "alaitake learns patterns from repeated letters and words.\n",
        "alaitake trains from random starting parameters.\n",
        "alaitake measures training loss and validation loss.\n",
        "alaitake saves checkpoints and resumes training safely.\n",
        "alaitake is implemented in native C++ with no external runtime.\n",
        "alaitake builds a small model and observes it learn.\n",
    };
    return RequireResult(alaitake::TextDataset::Create(
        std::move(documents), ValidProvenance()));
}

std::string TrainingCorpus() {
    const alaitake::TextDataset dataset = MakeTrainingDataset();
    std::string corpus;
    for (const std::string& document : dataset.Documents()) {
        corpus.append(document);
        corpus.push_back('\n');
    }
    return corpus;
}

alaitake::Tokenizer MakeTrainingTokenizer() {
    alaitake::TokenizerTrainingOptions options;
    options.vocabularySize = alaitake::ByteLevelBaseVocabularySize;
    options.minimumPairFrequency = 2;
    return RequireResult(alaitake::Tokenizer::TrainByteLevelBpe(
        TrainingCorpus(), options));
}

alaitake::DataPipelineConfig TrainingDataConfig() {
    alaitake::DataPipelineConfig config;
    config.sequenceLength = 8;
    config.stride = 4;
    config.batchSize = 2;
    config.validationFraction = 0.2;
    config.shuffleTraining = true;
    config.shuffleSeed = 12345;
    config.dropLastTrainingBatch = true;
    config.maximumVocabularySize = alaitake::ByteLevelBaseVocabularySize;
    config.encodeOptions = {};
    return config;
}

alaitake::DataPipeline MakeTrainingPipeline(
    const alaitake::TextDataset& dataset,
    const alaitake::Tokenizer& tokenizer,
    const alaitake::DataPipelineConfig& config) {
    return RequireResult(
        alaitake::DataPipeline::Create(dataset, tokenizer, config));
}

alaitake::ModelConfig TrainingModelConfig() {
    alaitake::ModelConfig config;
    config.vocabularySize = alaitake::ByteLevelBaseVocabularySize;
    config.embeddingDimension = 8;
    config.transformerLayers = 1;
    config.attentionHeadCount = 2;
    config.feedForwardDimension = 16;
    config.contextLength = 12;
    config.layerNormEpsilon = 1.0e-5;
    config.initializationStandardDeviation = 0.05;
    config.dataType = alaitake::DataType::Float64;
    config.positionalEncoding =
        alaitake::PositionalEncodingType::LearnedAbsolute;
    config.feedForwardActivation = alaitake::ActivationType::Gelu;
    return config;
}

alaitake::TrainingConfig TrainingConfigFor(std::size_t totalSteps) {
    alaitake::TrainingConfig config;
    config.totalSteps = totalSteps;
    config.gradientClipNorm = 1.0;
    config.optimizer.learningRate = 0.03;
    config.optimizer.beta1 = 0.9;
    config.optimizer.beta2 = 0.999;
    config.optimizer.epsilon = 1.0e-8;
    config.optimizer.weightDecay = 0.01;
    config.schedule.initialLearningRate = 0.03;
    config.schedule.minimumLearningRate = 0.003;
    config.schedule.warmupSteps = 2;
    config.schedule.totalSteps = 16;
    return config;
}

alaitake::ModelConfig TinyGradientModelConfig() {
    alaitake::ModelConfig config;
    config.vocabularySize = 4;
    config.embeddingDimension = 2;
    config.transformerLayers = 1;
    config.attentionHeadCount = 1;
    config.feedForwardDimension = 4;
    config.contextLength = 3;
    config.layerNormEpsilon = 1.0e-5;
    config.initializationStandardDeviation = 0.08;
    config.dataType = alaitake::DataType::Float64;
    config.positionalEncoding =
        alaitake::PositionalEncodingType::LearnedAbsolute;
    config.feedForwardActivation = alaitake::ActivationType::Gelu;
    return config;
}

alaitake::GradientCheckOptions TightGradientOptions() {
    alaitake::GradientCheckOptions options;
    options.epsilon = 1.0e-5;
    options.absoluteTolerance = 2.0e-5;
    options.relativeTolerance = 2.0e-4;
    return options;
}

}  // namespace

ALAITAKE_TEST_CASE(TextDatasetEnforcesProvenanceQualityAndPreprocessing) {
    {
        const std::string raw("\xEF\xBB\xBF  Hello\r\nworld  ");
        const std::string processed = alaitake::PreprocessText(raw);
        ALAITAKE_EXPECT_EQ(processed, std::string("Hello\nworld"));

        alaitake::TextPreprocessingOptions disabled;
        disabled.normalizeLineEndings = false;
        disabled.stripByteOrderMark = false;
        disabled.trimWhitespace = false;
        const std::string preserved = alaitake::PreprocessText(raw, disabled);
        ALAITAKE_EXPECT_EQ(preserved, raw);
    }

    {
        alaitake::DatasetProvenance provenance = ValidProvenance();
        provenance.name = "  Stage 06 fixture  ";
        const alaitake::Result<alaitake::TextDataset> created =
            alaitake::TextDataset::Create(
                {std::string("\xEF\xBB\xBF  Hello\r\nworld  ")},
                provenance);
        ALAITAKE_EXPECT_TRUE(created.IsOk());
        if (created) {
            const alaitake::TextDataset& dataset = created.Value();
            ALAITAKE_EXPECT_EQ(dataset.DocumentCount(), std::size_t{1});
            ALAITAKE_EXPECT_EQ(dataset.TotalCharacters(), std::size_t{11});
            ALAITAKE_EXPECT_EQ(dataset.Documents()[0],
                               std::string("Hello\nworld"));
            ALAITAKE_EXPECT_EQ(dataset.Provenance().name,
                               std::string("Stage 06 fixture"));
        }
    }

    {
        const std::vector<std::string> fields{"", "   ", "unknown", "UNSPECIFIED",
                                              "tbd"};
        for (const std::string& field : fields) {
            alaitake::DatasetProvenance provenance = ValidProvenance();
            provenance.name = field;
            const alaitake::Status status = provenance.Validate();
            ALAITAKE_EXPECT_EQ(status.Code(),
                               alaitake::ErrorCode::InvalidArgument);

            provenance = ValidProvenance();
            provenance.source = field;
            ALAITAKE_EXPECT_EQ(provenance.Validate().Code(),
                               alaitake::ErrorCode::InvalidArgument);

            provenance = ValidProvenance();
            provenance.license = field;
            ALAITAKE_EXPECT_EQ(provenance.Validate().Code(),
                               alaitake::ErrorCode::InvalidArgument);

            provenance = ValidProvenance();
            provenance.version = field;
            ALAITAKE_EXPECT_EQ(provenance.Validate().Code(),
                               alaitake::ErrorCode::InvalidArgument);
        }
        ALAITAKE_EXPECT_TRUE(ValidProvenance().Validate().IsOk());
    }

    {
        alaitake::DatasetQualityPolicy policy;
        policy.minimumDocumentCount = 0;
        ALAITAKE_EXPECT_EQ(policy.Validate().Code(),
                           alaitake::ErrorCode::InvalidArgument);

        policy = alaitake::DatasetQualityPolicy{};
        policy.minimumDocumentCharacters = 0;
        ALAITAKE_EXPECT_EQ(policy.Validate().Code(),
                           alaitake::ErrorCode::InvalidArgument);

        policy = alaitake::DatasetQualityPolicy{};
        policy.minimumTotalCharacters = 0;
        ALAITAKE_EXPECT_EQ(policy.Validate().Code(),
                           alaitake::ErrorCode::InvalidArgument);

        policy = alaitake::DatasetQualityPolicy{};
        policy.maximumDuplicateFraction = -0.1;
        ALAITAKE_EXPECT_EQ(policy.Validate().Code(),
                           alaitake::ErrorCode::InvalidArgument);

        policy = alaitake::DatasetQualityPolicy{};
        policy.maximumDuplicateFraction = 1.1;
        ALAITAKE_EXPECT_EQ(policy.Validate().Code(),
                           alaitake::ErrorCode::InvalidArgument);

        policy = alaitake::DatasetQualityPolicy{};
        policy.maximumDuplicateFraction =
            std::numeric_limits<double>::quiet_NaN();
        ALAITAKE_EXPECT_EQ(policy.Validate().Code(),
                           alaitake::ErrorCode::InvalidArgument);
    }

    {
        alaitake::DatasetQualityPolicy policy;
        policy.minimumDocumentCount = 3;
        EXPECT_RESULT_CODE(
            alaitake::TextDataset::Create({"one", "two"}, ValidProvenance(),
                                          policy),
            alaitake::ErrorCode::InvalidArgument);

        policy = alaitake::DatasetQualityPolicy{};
        policy.minimumDocumentCharacters = 5;
        EXPECT_RESULT_CODE(
            alaitake::TextDataset::Create({"tiny", "enough"}, ValidProvenance(),
                                          policy),
            alaitake::ErrorCode::InvalidArgument);

        policy = alaitake::DatasetQualityPolicy{};
        policy.minimumTotalCharacters = 20;
        EXPECT_RESULT_CODE(
            alaitake::TextDataset::Create({"short", "text"}, ValidProvenance(),
                                          policy),
            alaitake::ErrorCode::InvalidArgument);

        policy = alaitake::DatasetQualityPolicy{};
        policy.maximumDuplicateFraction = 0.4;
        EXPECT_RESULT_CODE(
            alaitake::TextDataset::Create({"same", "same"}, ValidProvenance(),
                                          policy),
            alaitake::ErrorCode::InvalidArgument);

        policy.maximumDuplicateFraction = 0.5;
        const alaitake::Result<alaitake::TextDataset> duplicateAllowed =
            alaitake::TextDataset::Create({"same", "same"}, ValidProvenance(),
                                          policy);
        ALAITAKE_EXPECT_TRUE(duplicateAllowed.IsOk());
    }

    {
        TemporaryFile file("alaitake-stage06-dataset.txt");
        const std::string content =
            std::string("\xEF\xBB\xBF") +
            "first line\r\ncontinues\r\n\r\nsecond doc\r\n";
        WriteFile(file.Path(), content);
        const alaitake::Result<alaitake::TextDataset> loaded =
            alaitake::TextDataset::Load(file.Path(), ValidProvenance());
        ALAITAKE_EXPECT_TRUE(loaded.IsOk());
        if (loaded) {
            const alaitake::TextDataset& dataset = loaded.Value();
            ALAITAKE_EXPECT_EQ(dataset.DocumentCount(), std::size_t{2});
            ALAITAKE_EXPECT_EQ(dataset.Documents()[0],
                               std::string("first line\ncontinues"));
            ALAITAKE_EXPECT_EQ(dataset.Documents()[1],
                               std::string("second doc"));
        }

        alaitake::DatasetProvenance invalid = ValidProvenance();
        invalid.license = "unknown";
        EXPECT_RESULT_CODE(
            alaitake::TextDataset::Load(file.Path(), invalid),
            alaitake::ErrorCode::InvalidArgument);
    }

    {
        const std::string missing =
            (std::filesystem::temp_directory_path() /
             "alaitake-stage06-definitely-missing-dataset.txt")
                .string();
        EXPECT_RESULT_CODE(alaitake::TextDataset::Load(missing, ValidProvenance()),
                           alaitake::ErrorCode::IoFailure);
    }
}

ALAITAKE_TEST_CASE(DataPipelineCreatesDeterministicNextTokenBatches) {
    const alaitake::TextDataset dataset = MakeTrainingDataset();
    const alaitake::Tokenizer tokenizer = MakeTrainingTokenizer();
    ALAITAKE_EXPECT_EQ(tokenizer.GetVocabulary().Size(),
                       alaitake::ByteLevelBaseVocabularySize);

    const alaitake::DataPipelineConfig config = TrainingDataConfig();
    const alaitake::DataPipeline pipeline =
        MakeTrainingPipeline(dataset, tokenizer, config);
    ALAITAKE_EXPECT_EQ(pipeline.Provenance().license,
                       std::string("CC0-1.0"));
    ALAITAKE_EXPECT_EQ(pipeline.TotalTokenCount(),
                       dataset.TotalCharacters());
    ALAITAKE_EXPECT_EQ(pipeline.TrainingTokenCount() +
                           pipeline.ValidationTokenCount(),
                       pipeline.TotalTokenCount());
    ALAITAKE_EXPECT_TRUE(pipeline.ValidationTokenCount() > 0);
    ALAITAKE_EXPECT_TRUE(pipeline.TrainingSampleCount() > 0);
    ALAITAKE_EXPECT_TRUE(pipeline.ValidationSampleCount() > 0);
    ALAITAKE_EXPECT_TRUE(pipeline.TrainingBatchCount() > 0);
    ALAITAKE_EXPECT_TRUE(pipeline.ValidationBatchCount() > 0);
    ALAITAKE_EXPECT_EQ(pipeline.MaximumTokenId(),
                       alaitake::TokenId{125});

    for (std::size_t step = 0; step < 4; ++step) {
        const alaitake::SequenceBatch byStep =
            RequireResult(pipeline.TrainingBatchForStep(step));
        const alaitake::SequenceBatch byEpoch =
            RequireResult(pipeline.TrainingBatch(
                step / pipeline.TrainingBatchCount(),
                step % pipeline.TrainingBatchCount()));
        EXPECT_TENSORS_NEAR(byStep.inputs, byEpoch.inputs, 0.0,
                            "training step inputs");
        EXPECT_TENSORS_NEAR(byStep.targets, byEpoch.targets, 0.0,
                            "training step targets");
    }

    {
        const alaitake::SequenceBatch batch =
            RequireResult(pipeline.TrainingBatch(0, 0));
        ALAITAKE_EXPECT_EQ(batch.inputs.Shape().Dimension(0), std::size_t{2});
        ALAITAKE_EXPECT_EQ(batch.inputs.Shape().Dimension(1), std::size_t{8});
        ALAITAKE_EXPECT_EQ(batch.targets.Shape().Dimension(0), std::size_t{2});
        ALAITAKE_EXPECT_EQ(batch.targets.Shape().Dimension(1), std::size_t{8});
        const std::int32_t* inputs = batch.inputs.Data<std::int32_t>();
        const std::int32_t* targets = batch.targets.Data<std::int32_t>();
        for (std::size_t sample = 0; sample < 2; ++sample) {
            for (std::size_t position = 0; position < 7; ++position) {
                ALAITAKE_EXPECT_EQ(
                    targets[sample * 8 + position],
                    inputs[sample * 8 + position + 1]);
            }
        }
    }

    {
        const alaitake::DataPipelineConfig noShuffleConfig =
            TrainingDataConfig();
        alaitake::DataPipelineConfig unshuffled = noShuffleConfig;
        unshuffled.shuffleTraining = false;
        const alaitake::DataPipeline unshuffledPipeline =
            MakeTrainingPipeline(dataset, tokenizer, unshuffled);

        std::vector<alaitake::TokenId> expectedTokens;
        for (const std::string& document : dataset.Documents()) {
            const std::vector<alaitake::TokenId> encoded =
                RequireResult(tokenizer.Encode(document));
            expectedTokens.insert(expectedTokens.end(), encoded.begin(),
                                  encoded.end());
        }
        ALAITAKE_EXPECT_EQ(expectedTokens.size(), pipeline.TotalTokenCount());

        const alaitake::SequenceBatch first =
            RequireResult(unshuffledPipeline.TrainingBatch(0, 0));
        const std::int32_t* inputs = first.inputs.Data<std::int32_t>();
        const std::int32_t* targets = first.targets.Data<std::int32_t>();
        for (std::size_t position = 0; position < 8; ++position) {
            ALAITAKE_EXPECT_EQ(
                static_cast<alaitake::TokenId>(inputs[position]),
                expectedTokens[position]);
            ALAITAKE_EXPECT_EQ(
                static_cast<alaitake::TokenId>(targets[position]),
                expectedTokens[position + 1U]);
            ALAITAKE_EXPECT_EQ(
                static_cast<alaitake::TokenId>(inputs[8 + position]),
                expectedTokens[4 + position]);
            ALAITAKE_EXPECT_EQ(
                static_cast<alaitake::TokenId>(targets[8 + position]),
                expectedTokens[5 + position]);
        }

        const std::size_t validationOffset =
            unshuffledPipeline.TrainingTokenCount();
        const alaitake::SequenceBatch validation =
            RequireResult(unshuffledPipeline.ValidationBatch(0));
        const std::int32_t* validationInputs =
            validation.inputs.Data<std::int32_t>();
        const std::int32_t* validationTargets =
            validation.targets.Data<std::int32_t>();
        for (std::size_t position = 0; position < 8; ++position) {
            ALAITAKE_EXPECT_EQ(
                static_cast<alaitake::TokenId>(
                    validationInputs[position]),
                expectedTokens[validationOffset + position]);
            ALAITAKE_EXPECT_EQ(
                static_cast<alaitake::TokenId>(
                    validationTargets[position]),
                expectedTokens[validationOffset + position + 1U]);
        }
    }

    {
        const alaitake::DataPipeline second =
            MakeTrainingPipeline(dataset, tokenizer, config);
        for (std::size_t epoch = 0; epoch < 2; ++epoch) {
            for (std::size_t batchIndex = 0;
                 batchIndex < pipeline.TrainingBatchCount(); ++batchIndex) {
                const alaitake::SequenceBatch first =
                    RequireResult(pipeline.TrainingBatch(epoch, batchIndex));
                const alaitake::SequenceBatch other =
                    RequireResult(second.TrainingBatch(epoch, batchIndex));
                EXPECT_TENSORS_NEAR(first.inputs, other.inputs, 0.0,
                                    "reproducible shuffled inputs");
                EXPECT_TENSORS_NEAR(first.targets, other.targets, 0.0,
                                    "reproducible shuffled targets");
            }
        }

        alaitake::DataPipelineConfig differentSeed = config;
        differentSeed.shuffleSeed = 987654;
        const alaitake::DataPipeline shuffled =
            MakeTrainingPipeline(dataset, tokenizer, differentSeed);
        bool anyDifference = false;
        for (std::size_t batchIndex = 0;
             batchIndex < pipeline.TrainingBatchCount(); ++batchIndex) {
            const alaitake::SequenceBatch first =
                RequireResult(pipeline.TrainingBatch(0, batchIndex));
            const alaitake::SequenceBatch other =
                RequireResult(shuffled.TrainingBatch(0, batchIndex));
            const std::int32_t* firstData = first.inputs.Data<std::int32_t>();
            const std::int32_t* otherData = other.inputs.Data<std::int32_t>();
            for (std::size_t index = 0; index < first.inputs.NumElements();
                 ++index) {
                if (firstData[index] != otherData[index]) {
                    anyDifference = true;
                    break;
                }
            }
            if (anyDifference) {
                break;
            }
        }
        ALAITAKE_EXPECT_TRUE(anyDifference);
    }

    {
        alaitake::DataPipelineConfig partialConfig = TrainingDataConfig();
        partialConfig.stride = 7;
        partialConfig.dropLastTrainingBatch = false;
        const alaitake::DataPipeline partial =
            MakeTrainingPipeline(dataset, tokenizer, partialConfig);
        ALAITAKE_EXPECT_EQ(partial.TrainingSampleCount() % 2U, std::size_t{1});
        ALAITAKE_EXPECT_EQ(partial.TrainingBatchCount(),
                           partial.TrainingSampleCount() / 2U + 1U);
        const alaitake::SequenceBatch last =
            RequireResult(partial.TrainingBatch(
                0, partial.TrainingBatchCount() - 1U));
        ALAITAKE_EXPECT_EQ(last.inputs.Shape().Dimension(0), std::size_t{1});

        alaitake::DataPipelineConfig dropConfig = partialConfig;
        dropConfig.dropLastTrainingBatch = true;
        const alaitake::DataPipeline dropped =
            MakeTrainingPipeline(dataset, tokenizer, dropConfig);
        ALAITAKE_EXPECT_EQ(dropped.TrainingBatchCount(),
                           partial.TrainingSampleCount() / 2U);
        EXPECT_RESULT_CODE(
            dropped.TrainingBatch(0, dropped.TrainingBatchCount()),
            alaitake::ErrorCode::OutOfRange);
    }

    {
        const alaitake::DataPipelineConfig noValidationConfig =
            TrainingDataConfig();
        alaitake::DataPipelineConfig noValidation = noValidationConfig;
        noValidation.validationFraction = 0.0;
        const alaitake::DataPipeline noValidationPipeline =
            MakeTrainingPipeline(dataset, tokenizer, noValidation);
        ALAITAKE_EXPECT_EQ(noValidationPipeline.ValidationTokenCount(),
                           std::size_t{0});
        ALAITAKE_EXPECT_EQ(noValidationPipeline.ValidationBatchCount(),
                           std::size_t{0});
        EXPECT_RESULT_CODE(noValidationPipeline.ValidationBatch(0),
                           alaitake::ErrorCode::OutOfRange);
    }

    {
        alaitake::DataPipelineConfig invalid = TrainingDataConfig();
        invalid.sequenceLength = 0;
        EXPECT_RESULT_CODE(
            alaitake::DataPipeline::Create(dataset, tokenizer, invalid),
            alaitake::ErrorCode::InvalidArgument);

        invalid = TrainingDataConfig();
        invalid.batchSize = 0;
        EXPECT_RESULT_CODE(
            alaitake::DataPipeline::Create(dataset, tokenizer, invalid),
            alaitake::ErrorCode::InvalidArgument);

        invalid = TrainingDataConfig();
        invalid.validationFraction = 1.0;
        EXPECT_RESULT_CODE(
            alaitake::DataPipeline::Create(dataset, tokenizer, invalid),
            alaitake::ErrorCode::InvalidArgument);

        invalid = TrainingDataConfig();
        invalid.maximumVocabularySize = 100;
        EXPECT_RESULT_CODE(
            alaitake::DataPipeline::Create(dataset, tokenizer, invalid),
            alaitake::ErrorCode::InvalidArgument);

        const alaitake::TextDataset tinyDataset = RequireResult(
            alaitake::TextDataset::Create({"abc"}, ValidProvenance()));
        alaitake::DataPipelineConfig tooLong = TrainingDataConfig();
        tooLong.validationFraction = 0.0;
        tooLong.maximumVocabularySize = 0;
        EXPECT_RESULT_CODE(
            alaitake::DataPipeline::Create(tinyDataset, tokenizer, tooLong),
            alaitake::ErrorCode::InvalidArgument);
    }
}

ALAITAKE_TEST_CASE(CrossEntropyLossComputesSoftmaxObjectiveAndGradient) {
    const alaitake::Tensor targets =
        MakeTensor<std::int32_t>({2, 2}, {0, 2, 1, 0});
    alaitake::Variable logits = RequireParameter(MakeTensor<double>(
        {2, 2, 3},
        {1.0, -1.0, 0.0, 0.5, 0.0, 0.5, -2.0, 2.0, 1.0, 0.0, 0.0, 0.0}));

    const alaitake::Result<alaitake::Variable> lossResult =
        alaitake::CrossEntropyLoss(logits, targets);
    ALAITAKE_EXPECT_TRUE(lossResult.IsOk());
    if (!lossResult) {
        return;
    }
    const alaitake::Variable& loss = lossResult.Value();
    ALAITAKE_EXPECT_TRUE(loss.Value().Shape().IsScalar());

    const double* logitsData = logits.Value().Data<double>();
    const std::int32_t* targetData = targets.Data<std::int32_t>();
    double expectedLoss = 0.0;
    for (std::size_t token = 0; token < 4; ++token) {
        const double* row = logitsData + token * 3U;
        double maximum = row[0];
        for (std::size_t vocabulary = 1; vocabulary < 3; ++vocabulary) {
            if (row[vocabulary] > maximum) {
                maximum = row[vocabulary];
            }
        }
        double exponentialSum = 0.0;
        for (std::size_t vocabulary = 0; vocabulary < 3; ++vocabulary) {
            exponentialSum += std::exp(row[vocabulary] - maximum);
        }
        expectedLoss +=
            (maximum + std::log(exponentialSum)) -
            row[static_cast<std::size_t>(targetData[token])];
    }
    expectedLoss /= 4.0;
    ALAITAKE_EXPECT_NEAR(loss.Value().Data<double>()[0], expectedLoss,
                         1.0e-12);

    RequireOk(loss.Backward());
    const double* gradientData = logits.Gradient().Data<double>();
    for (std::size_t token = 0; token < 4; ++token) {
        const double* row = logitsData + token * 3U;
        double maximum = row[0];
        for (std::size_t vocabulary = 1; vocabulary < 3; ++vocabulary) {
            if (row[vocabulary] > maximum) {
                maximum = row[vocabulary];
            }
        }
        double exponentialSum = 0.0;
        for (std::size_t vocabulary = 0; vocabulary < 3; ++vocabulary) {
            exponentialSum += std::exp(row[vocabulary] - maximum);
        }
        const std::size_t target =
            static_cast<std::size_t>(targetData[token]);
        for (std::size_t vocabulary = 0; vocabulary < 3; ++vocabulary) {
            const double probability =
                std::exp(row[vocabulary] - maximum) / exponentialSum;
            const double indicator = vocabulary == target ? 1.0 : 0.0;
            ALAITAKE_EXPECT_NEAR(
                gradientData[token * 3U + vocabulary],
                (probability - indicator) / 4.0, 1.0e-12);
        }
    }

    {
        const alaitake::Tensor smallTargets =
            MakeTensor<std::int32_t>({1, 2}, {0, 1});
        alaitake::Variable smallLogits = RequireParameter(MakePatternTensor<double>(
            {1, 2, 2}, -0.3, 0.2));
        const alaitake::Result<alaitake::GradientCheckReport> report =
            alaitake::CheckGradients(
                {smallLogits},
                [smallTargets](const std::vector<alaitake::Variable>& parameters)
                    -> alaitake::Result<alaitake::Variable> {
                    return alaitake::CrossEntropyLoss(parameters[0],
                                                      smallTargets);
                },
                TightGradientOptions());
        ALAITAKE_EXPECT_TRUE(report.IsOk());
        if (report) {
            ALAITAKE_EXPECT_TRUE(report.Value().passed);
        }
    }

    {
        alaitake::Variable rankTwoLogits =
            RequireParameter(MakePatternTensor<double>({2, 2}, 0.0, 0.1));
        EXPECT_RESULT_CODE(
            alaitake::CrossEntropyLoss(rankTwoLogits, targets),
            alaitake::ErrorCode::InvalidArgument);
        EXPECT_RESULT_CODE(
            alaitake::CrossEntropyLoss(
                logits, MakeTensor<float>({2, 2}, {0.0F, 1.0F, 2.0F, 0.0F})),
            alaitake::ErrorCode::NotSupported);
        EXPECT_RESULT_CODE(
            alaitake::CrossEntropyLoss(
                logits, MakeTensor<std::int32_t>({1, 2}, {0, 1})),
            alaitake::ErrorCode::InvalidArgument);
        EXPECT_RESULT_CODE(
            alaitake::CrossEntropyLoss(
                logits, MakeTensor<std::int32_t>({2, 2}, {0, 3, 1, 0})),
            alaitake::ErrorCode::OutOfRange);
        EXPECT_RESULT_CODE(
            alaitake::CrossEntropyLoss(
                logits, MakeTensor<std::int32_t>({2, 2}, {0, -1, 1, 0})),
            alaitake::ErrorCode::OutOfRange);
    }
}

ALAITAKE_TEST_CASE(ModelOrientedOperationsPassGradientChecks) {
    {
        const alaitake::Tensor tokenIds =
            MakeTensor<std::int32_t>({1, 3}, {0, 2, 0});
        alaitake::Variable table = RequireParameter(MakePatternTensor<double>(
            {4, 3}, -0.4, 0.11));
        const alaitake::Result<alaitake::GradientCheckReport> report =
            alaitake::CheckGradients(
                {table},
                [tokenIds](const std::vector<alaitake::Variable>& parameters)
                    -> alaitake::Result<alaitake::Variable> {
                    alaitake::Result<alaitake::Variable> embedded =
                        alaitake::EmbeddingLookup(parameters[0], tokenIds);
                    if (!embedded) {
                        return embedded;
                    }
                    return alaitake::Sum(embedded.Value());
                },
                TightGradientOptions());
        ALAITAKE_EXPECT_TRUE(report.IsOk());
        if (report) {
            ALAITAKE_EXPECT_TRUE(report.Value().passed);
        }

        alaitake::Variable outOfRangeTable = RequireParameter(
            MakePatternTensor<double>({4, 3}, 0.0, 0.1));
        EXPECT_RESULT_CODE(
            alaitake::EmbeddingLookup(
                outOfRangeTable, MakeTensor<std::int32_t>({1, 1}, {4})),
            alaitake::ErrorCode::OutOfRange);
        EXPECT_RESULT_CODE(
            alaitake::EmbeddingLookup(
                outOfRangeTable, MakeTensor<float>({1, 1}, {1.0F})),
            alaitake::ErrorCode::NotSupported);
        EXPECT_RESULT_CODE(
            alaitake::EmbeddingLookup(
                outOfRangeTable, MakeTensor<std::int32_t>({1, 1, 1}, {1})),
            alaitake::ErrorCode::InvalidArgument);
    }

    {
        alaitake::Variable tokenEmbeddings = RequireParameter(
            MakePatternTensor<double>({2, 2, 3}, -0.3, 0.07));
        alaitake::Variable positional = RequireParameter(
            MakePatternTensor<double>({3, 3}, 0.2, -0.04));
        const alaitake::Result<alaitake::GradientCheckReport> report =
            alaitake::CheckGradients(
                {tokenEmbeddings, positional},
                [](const std::vector<alaitake::Variable>& parameters)
                    -> alaitake::Result<alaitake::Variable> {
                    alaitake::Result<alaitake::Variable> added =
                        alaitake::AddPositional(parameters[0], parameters[1]);
                    if (!added) {
                        return added;
                    }
                    return alaitake::Sum(added.Value());
                },
                TightGradientOptions());
        ALAITAKE_EXPECT_TRUE(report.IsOk());
        if (report) {
            ALAITAKE_EXPECT_TRUE(report.Value().passed);
        }
    }

    {
        alaitake::Variable weight = RequireParameter(
            MakePatternTensor<double>({3, 2}, -0.25, 0.09));
        alaitake::Variable bias = RequireParameter(
            MakePatternTensor<double>({2}, 0.1, -0.05));
        const alaitake::Tensor input =
            MakePatternTensor<double>({2, 2, 3}, -0.2, 0.13);
        const alaitake::Result<alaitake::GradientCheckReport> report =
            alaitake::CheckGradients(
                {weight, bias},
                [input](const std::vector<alaitake::Variable>& parameters)
                    -> alaitake::Result<alaitake::Variable> {
                    alaitake::Result<alaitake::Variable> inputConstant =
                        alaitake::CreateConstant(input);
                    if (!inputConstant) {
                        return inputConstant;
                    }
                    alaitake::Result<alaitake::Variable> projected =
                        alaitake::Linear(inputConstant.Value(),
                                         parameters[0], parameters[1]);
                    if (!projected) {
                        return projected;
                    }
                    return alaitake::Sum(projected.Value());
                },
                TightGradientOptions());
        ALAITAKE_EXPECT_TRUE(report.IsOk());
        if (report) {
            ALAITAKE_EXPECT_TRUE(report.Value().passed);
        }

        alaitake::Variable wrongRank = RequireParameter(
            MakePatternTensor<double>({3, 2}, -0.1, 0.05));
        EXPECT_RESULT_CODE(
            alaitake::Linear(RequireConstant(MakePatternTensor<double>(
                                {2, 2}, 0.0, 0.1)),
                             wrongRank, bias),
            alaitake::ErrorCode::InvalidArgument);
    }

    {
        alaitake::Variable input = RequireParameter(
            MakePatternTensor<double>({2, 2, 3}, -0.4, 0.16));
        alaitake::Variable scale = RequireParameter(
            MakeTensor<double>({3}, {1.0, 0.5, 1.5}));
        alaitake::Variable offset = RequireParameter(
            MakeTensor<double>({3}, {0.1, -0.2, 0.3}));
        const alaitake::Result<alaitake::GradientCheckReport> report =
            alaitake::CheckGradients(
                {input, scale, offset},
                [](const std::vector<alaitake::Variable>& parameters)
                    -> alaitake::Result<alaitake::Variable> {
                    alaitake::Result<alaitake::Variable> normalized =
                        alaitake::LayerNorm(parameters[0], parameters[1],
                                            parameters[2], 1.0e-5);
                    if (!normalized) {
                        return normalized;
                    }
                    return alaitake::Sum(normalized.Value());
                },
                TightGradientOptions());
        ALAITAKE_EXPECT_TRUE(report.IsOk());
        if (report) {
            ALAITAKE_EXPECT_TRUE(report.Value().passed);
        }

        EXPECT_RESULT_CODE(
            alaitake::LayerNorm(input, scale, offset, 0.0),
            alaitake::ErrorCode::InvalidArgument);
        EXPECT_RESULT_CODE(
            alaitake::LayerNorm(input, scale, offset,
                                std::numeric_limits<double>::quiet_NaN()),
            alaitake::ErrorCode::InvalidArgument);
    }

    {
        alaitake::Variable input = RequireParameter(
            MakePatternTensor<double>({2, 2, 3}, -0.7, 0.19));
        const alaitake::Result<alaitake::GradientCheckReport> report =
            alaitake::CheckGradients(
                {input},
                [](const std::vector<alaitake::Variable>& parameters)
                    -> alaitake::Result<alaitake::Variable> {
                    alaitake::Result<alaitake::Variable> activated =
                        alaitake::Gelu(parameters[0]);
                    if (!activated) {
                        return activated;
                    }
                    return alaitake::Sum(activated.Value());
                },
                TightGradientOptions());
        ALAITAKE_EXPECT_TRUE(report.IsOk());
        if (report) {
            ALAITAKE_EXPECT_TRUE(report.Value().passed);
        }
    }

    {
        alaitake::Variable query = RequireParameter(
            MakePatternTensor<double>({2, 3, 4}, -0.3, 0.043));
        alaitake::Variable key = RequireParameter(
            MakePatternTensor<double>({2, 3, 4}, 0.15, -0.031));
        alaitake::Variable value = RequireParameter(
            MakePatternTensor<double>({2, 3, 4}, -0.05, 0.027));
        alaitake::GradientCheckOptions options = TightGradientOptions();
        options.absoluteTolerance = 3.0e-5;
        options.relativeTolerance = 5.0e-4;
        const alaitake::Result<alaitake::GradientCheckReport> report =
            alaitake::CheckGradients(
                {query, key, value},
                [](const std::vector<alaitake::Variable>& parameters)
                    -> alaitake::Result<alaitake::Variable> {
                    alaitake::Result<alaitake::Variable> context =
                        alaitake::CausalSelfAttention(parameters[0],
                                                      parameters[1],
                                                      parameters[2], 2);
                    if (!context) {
                        return context;
                    }
                    return alaitake::Sum(context.Value());
                },
                options);
        ALAITAKE_EXPECT_TRUE(report.IsOk());
        if (report) {
            ALAITAKE_EXPECT_TRUE(report.Value().passed);
        }

        alaitake::Variable badHeadCount = RequireParameter(
            MakePatternTensor<double>({1, 2, 4}, 0.0, 0.1));
        EXPECT_RESULT_CODE(
            alaitake::CausalSelfAttention(badHeadCount, badHeadCount,
                                          badHeadCount, 3),
            alaitake::ErrorCode::InvalidArgument);
    }

    {
        const alaitake::Tensor queryData =
            MakeTensor<double>({1, 3, 2}, {0.5, -0.2, 0.1, 0.3, -0.4, 0.2});
        const alaitake::Tensor keyBase =
            MakeTensor<double>({1, 3, 2}, {0.2, 0.1, -0.3, 0.4, 0.5, -0.1});
        const alaitake::Tensor valueBase =
            MakeTensor<double>({1, 3, 2}, {1.0, 0.0, 0.0, 1.0, 0.5, -0.5});
        alaitake::Tensor keyModified = keyBase;
        alaitake::Tensor valueModified = valueBase;
        keyModified.Data<double>()[2] = 3.0;
        keyModified.Data<double>()[3] = -2.0;
        keyModified.Data<double>()[4] = -4.0;
        keyModified.Data<double>()[5] = 5.0;
        valueModified.Data<double>()[2] = 7.0;
        valueModified.Data<double>()[3] = -6.0;
        valueModified.Data<double>()[4] = 8.0;
        valueModified.Data<double>()[5] = -9.0;

        const alaitake::Variable queryConstant =
            RequireConstant(queryData);
        const alaitake::Result<alaitake::Variable> base =
            alaitake::CausalSelfAttention(
                queryConstant, RequireConstant(keyBase),
                RequireConstant(valueBase), 1);
        const alaitake::Result<alaitake::Variable> modified =
            alaitake::CausalSelfAttention(
                queryConstant, RequireConstant(keyModified),
                RequireConstant(valueModified), 1);
        ALAITAKE_EXPECT_TRUE(base.IsOk());
        ALAITAKE_EXPECT_TRUE(modified.IsOk());
        if (base && modified) {
            const double* baseData = base.Value().Value().Data<double>();
            const double* modifiedData =
                modified.Value().Value().Data<double>();
            ALAITAKE_EXPECT_NEAR(baseData[0], modifiedData[0], 1.0e-12);
            ALAITAKE_EXPECT_NEAR(baseData[1], modifiedData[1], 1.0e-12);
            ALAITAKE_EXPECT_TRUE(std::fabs(baseData[4] - modifiedData[4]) >
                                 1.0e-6);
        }
    }
}

ALAITAKE_TEST_CASE(DifferentiableModelMatchesInferenceAndBackpropagates) {
    {
        const alaitake::ModelConfig config = TinyGradientModelConfig();
        alaitake::AlaitakeModel model =
            RequireResult(alaitake::ModelFactory::Create(config, 77));
        alaitake::DifferentiableModel differentiable =
            RequireResult(alaitake::DifferentiableModel::Create(model));
        ALAITAKE_EXPECT_EQ(differentiable.ParameterTensorCount(),
                           model.ParameterTensors().size());
        const std::vector<const alaitake::Tensor*> modelTensors =
            model.ParameterTensors();
        const std::vector<alaitake::Variable>& parameters =
            differentiable.Parameters();
        ALAITAKE_EXPECT_EQ(parameters.size(), modelTensors.size());
        for (std::size_t index = 0; index < parameters.size(); ++index) {
            ALAITAKE_EXPECT_TRUE(&parameters[index].Value() ==
                                 modelTensors[index]);
        }

        const alaitake::Tensor inputs =
            MakeTensor<std::int32_t>({1, 2}, {0, 2});
        const alaitake::Tensor targets =
            MakeTensor<std::int32_t>({1, 2}, {2, 3});
        const alaitake::Logits inferenceLogits =
            RequireResult(model.Forward(inputs));
        const alaitake::Variable differentiableLogits =
            RequireResult(differentiable.Forward(inputs));
        EXPECT_TENSORS_NEAR(differentiableLogits.Value(),
                            inferenceLogits.Values(), 1.0e-12,
                            "differentiable model forward");

        const alaitake::Variable loss =
            RequireResult(alaitake::CrossEntropyLoss(differentiableLogits,
                                                     targets));
        RequireOk(loss.Backward());

        std::vector<alaitake::Tensor> analyticGradients;
        analyticGradients.reserve(parameters.size());
        for (const alaitake::Variable& parameter : parameters) {
            ALAITAKE_EXPECT_TRUE(parameter.HasGradient());
            if (parameter.HasGradient()) {
                analyticGradients.push_back(parameter.Gradient());
            } else {
                analyticGradients.push_back(
                    alaitake::Tensor::Zeros(config.dataType,
                                            modelTensors[0]->Shape())
                        .Value());
            }
        }

        std::vector<alaitake::Tensor*> mutableParameters =
            model.MutableParameterTensors();
        ALAITAKE_EXPECT_EQ(mutableParameters.size(), analyticGradients.size());
        const double epsilon = 1.0e-5;
        for (std::size_t parameterIndex = 0;
             parameterIndex < mutableParameters.size(); ++parameterIndex) {
            alaitake::Tensor* parameter = mutableParameters[parameterIndex];
            double* data = parameter->Data<double>();
            const double* gradientData =
                analyticGradients[parameterIndex].Data<double>();
            for (std::size_t element = 0; element < parameter->NumElements();
                 ++element) {
                const double original = data[element];

                data[element] = original + epsilon;
                const alaitake::Variable plusLogits =
                    RequireResult(differentiable.Forward(inputs));
                const double plusLoss =
                    RequireResult(alaitake::CrossEntropyLoss(
                        plusLogits, targets))
                        .Value()
                        .Data<double>()[0];

                data[element] = original - epsilon;
                const alaitake::Variable minusLogits =
                    RequireResult(differentiable.Forward(inputs));
                const double minusLoss =
                    RequireResult(alaitake::CrossEntropyLoss(
                        minusLogits, targets))
                        .Value()
                        .Data<double>()[0];

                data[element] = original;
                const double numericalGradient =
                    (plusLoss - minusLoss) / (2.0 * epsilon);
                ALAITAKE_EXPECT_NEAR(gradientData[element],
                                     numericalGradient, 2.0e-5);
            }
        }

        const alaitake::Logits restoredLogits =
            RequireResult(model.Forward(inputs));
        EXPECT_TENSORS_NEAR(restoredLogits.Values(), inferenceLogits.Values(),
                            1.0e-12, "restored model forward");
    }

    {
        alaitake::ModelConfig config;
        config.vocabularySize = 6;
        config.embeddingDimension = 4;
        config.transformerLayers = 1;
        config.attentionHeadCount = 2;
        config.feedForwardDimension = 8;
        config.contextLength = 4;
        config.layerNormEpsilon = 1.0e-5;
        config.initializationStandardDeviation = 0.1;
        config.dataType = alaitake::DataType::Float32;
        config.positionalEncoding =
            alaitake::PositionalEncodingType::LearnedAbsolute;
        config.feedForwardActivation = alaitake::ActivationType::Relu;
        alaitake::AlaitakeModel model =
            RequireResult(alaitake::ModelFactory::Create(config, 19));
        alaitake::DifferentiableModel differentiable =
            RequireResult(alaitake::DifferentiableModel::Create(model));
        const alaitake::Tensor inputs =
            MakeTensor<std::int64_t>({2, 3}, {0, 5, 2, 1, 4, 3});
        const alaitake::Logits inferenceLogits =
            RequireResult(model.Forward(inputs));
        const alaitake::Variable differentiableLogits =
            RequireResult(differentiable.Forward(inputs));
        EXPECT_TENSORS_NEAR(differentiableLogits.Value(),
                            inferenceLogits.Values(), 1.0e-5,
                            "float32 relu model forward");
    }
}

ALAITAKE_TEST_CASE(TrainerTrainsSmallModelAndReportsMetrics) {
    const alaitake::TextDataset dataset = MakeTrainingDataset();
    const alaitake::Tokenizer tokenizer = MakeTrainingTokenizer();
    const alaitake::DataPipelineConfig dataConfig = TrainingDataConfig();
    alaitake::AlaitakeModel model = RequireResult(
        alaitake::ModelFactory::Create(TrainingModelConfig(), 20261223));
    const std::vector<alaitake::Tensor> initialParameters = [&model]() {
        std::vector<alaitake::Tensor> copy;
        for (const alaitake::Tensor* parameter : model.ParameterTensors()) {
            copy.push_back(*parameter);
        }
        return copy;
    }();

    std::vector<alaitake::TrainingStepMetrics> observed;
    std::vector<std::string> formatted;
    alaitake::TrainingObserver observer =
        [&observed, &formatted](const alaitake::TrainingStepMetrics& metrics) {
            observed.push_back(metrics);
            formatted.push_back(alaitake::FormatTrainingMetrics(metrics));
        };

    const alaitake::TrainingConfig config = TrainingConfigFor(16);
    alaitake::Trainer trainer = RequireResult(alaitake::Trainer::Create(
        std::move(model), MakeTrainingPipeline(dataset, tokenizer, dataConfig),
        config, observer));

    const double initialValidationLoss =
        RequireResult(trainer.EvaluateValidationLoss());
    ALAITAKE_EXPECT_TRUE(std::isfinite(initialValidationLoss));

    RequireOk(trainer.Train());
    ALAITAKE_EXPECT_EQ(trainer.GlobalStep(), std::size_t{16});
    ALAITAKE_EXPECT_EQ(trainer.History().size(), std::size_t{16});
    ALAITAKE_EXPECT_EQ(observed.size(), std::size_t{16});
    ALAITAKE_EXPECT_EQ(formatted.size(), std::size_t{16});
    ALAITAKE_EXPECT_EQ(trainer.Optimizer().StepCount(), std::size_t{16});
    ALAITAKE_EXPECT_TRUE(formatted[0].find("step=1") != std::string::npos);
    ALAITAKE_EXPECT_TRUE(formatted[0].find("loss=") != std::string::npos);
    ALAITAKE_EXPECT_TRUE(formatted[0].find("grad_norm=") !=
                         std::string::npos);

    for (std::size_t index = 0; index < trainer.History().size(); ++index) {
        const alaitake::TrainingStepMetrics& metrics =
            trainer.History()[index];
        ALAITAKE_EXPECT_EQ(metrics.step, index + 1U);
        ALAITAKE_EXPECT_EQ(observed[index].step, metrics.step);
        ALAITAKE_EXPECT_TRUE(std::isfinite(metrics.loss));
        ALAITAKE_EXPECT_TRUE(metrics.loss > 0.0);
        ALAITAKE_EXPECT_TRUE(std::isfinite(metrics.gradientNorm));
        ALAITAKE_EXPECT_TRUE(metrics.gradientNorm >= 0.0);
        ALAITAKE_EXPECT_TRUE(metrics.learningRate > 0.0);
        ALAITAKE_EXPECT_EQ(observed[index].loss, metrics.loss);
    }

    const double firstLoss = trainer.History().front().loss;
    const double finalLoss = trainer.History().back().loss;
    ALAITAKE_EXPECT_TRUE(finalLoss < firstLoss);

    const double finalValidationLoss =
        RequireResult(trainer.EvaluateValidationLoss());
    ALAITAKE_EXPECT_TRUE(std::isfinite(finalValidationLoss));
    ALAITAKE_EXPECT_TRUE(finalValidationLoss < initialValidationLoss);

    const std::vector<const alaitake::Tensor*> trainedParameters =
        trainer.Model().ParameterTensors();
    ALAITAKE_EXPECT_EQ(trainedParameters.size(), initialParameters.size());
    bool parametersChanged = false;
    for (std::size_t index = 0; index < trainedParameters.size(); ++index) {
        if (ReadElement(*trainedParameters[index], 0) !=
            ReadElement(initialParameters[index], 0)) {
            parametersChanged = true;
            break;
        }
    }
    ALAITAKE_EXPECT_TRUE(parametersChanged);

    const alaitake::SequenceBatch sampleBatch =
        RequireResult(trainer.Data().TrainingBatch(0, 0));
    const alaitake::Logits trainedLogits =
        RequireResult(trainer.Model().Forward(sampleBatch.inputs));
    ALAITAKE_EXPECT_EQ(trainedLogits.SequenceLength(), std::size_t{8});
    ALAITAKE_EXPECT_EQ(trainedLogits.VocabularySize(),
                       alaitake::ByteLevelBaseVocabularySize);
}

ALAITAKE_TEST_CASE(TrainerTrainStepsAndNextTokenEvaluationUseInferenceModel) {
    const alaitake::TextDataset dataset = MakeTrainingDataset();
    const alaitake::Tokenizer tokenizer = MakeTrainingTokenizer();
    const alaitake::DataPipelineConfig dataConfig = TrainingDataConfig();
    alaitake::Trainer trainer = RequireResult(alaitake::Trainer::Create(
        RequireResult(
            alaitake::ModelFactory::Create(TrainingModelConfig(), 71)),
        MakeTrainingPipeline(dataset, tokenizer, dataConfig),
        TrainingConfigFor(8)));

    ALAITAKE_EXPECT_EQ(trainer.TrainSteps(0).Code(),
                       alaitake::ErrorCode::InvalidArgument);
    ALAITAKE_EXPECT_EQ(trainer.TrainSteps(9).Code(),
                       alaitake::ErrorCode::InvalidArgument);
    RequireOk(trainer.TrainSteps(3));
    ALAITAKE_EXPECT_EQ(trainer.GlobalStep(), std::size_t{3});
    ALAITAKE_EXPECT_EQ(trainer.History().size(), std::size_t{3});
    RequireOk(trainer.TrainSteps(5));
    ALAITAKE_EXPECT_EQ(trainer.GlobalStep(), std::size_t{8});
    ALAITAKE_EXPECT_EQ(trainer.History().size(), std::size_t{8});
    ALAITAKE_EXPECT_EQ(trainer.TrainSteps(1).Code(),
                       alaitake::ErrorCode::InvalidArgument);

    const double trainerValidationLoss =
        RequireResult(trainer.EvaluateValidationLoss());
    const alaitake::NextTokenEvaluation evaluation =
        RequireResult(alaitake::EvaluateNextTokenPrediction(
            trainer.Model(), trainer.Data()));
    ALAITAKE_EXPECT_NEAR(evaluation.loss, trainerValidationLoss, 1.0e-12);
    ALAITAKE_EXPECT_TRUE(evaluation.accuracy >= 0.0);
    ALAITAKE_EXPECT_TRUE(evaluation.accuracy <= 1.0);
    ALAITAKE_EXPECT_TRUE(evaluation.tokenCount > 0U);
    ALAITAKE_EXPECT_EQ(evaluation.batchCount,
                       trainer.Data().ValidationBatchCount());

    TemporaryFile checkpointFile("alaitake-stage07-restore.ckpt");
    RequireOk(trainer.SaveCheckpoint(checkpointFile.Path()));
    const alaitake::Checkpoint checkpoint =
        RequireResult(alaitake::Checkpoint::Load(checkpointFile.Path()));
    alaitake::AlaitakeModel restored =
        RequireResult(checkpoint.RestoreModel());
    ALAITAKE_EXPECT_EQ(restored.Configuration().vocabularySize,
                       trainer.Model().Configuration().vocabularySize);
    ALAITAKE_EXPECT_EQ(restored.Configuration().embeddingDimension,
                       trainer.Model().Configuration().embeddingDimension);
    ALAITAKE_EXPECT_EQ(restored.Configuration().transformerLayers,
                       trainer.Model().Configuration().transformerLayers);
    ALAITAKE_EXPECT_EQ(restored.Configuration().attentionHeadCount,
                       trainer.Model().Configuration().attentionHeadCount);
    ALAITAKE_EXPECT_EQ(restored.Configuration().feedForwardDimension,
                       trainer.Model().Configuration().feedForwardDimension);
    ALAITAKE_EXPECT_EQ(restored.Configuration().contextLength,
                       trainer.Model().Configuration().contextLength);
    const std::vector<const alaitake::Tensor*> originalParameters =
        trainer.Model().ParameterTensors();
    const std::vector<const alaitake::Tensor*> restoredParameters =
        restored.ParameterTensors();
    ALAITAKE_EXPECT_EQ(restoredParameters.size(),
                       originalParameters.size());
    for (std::size_t index = 0; index < originalParameters.size();
         ++index) {
        EXPECT_TENSORS_NEAR(*restoredParameters[index],
                            *originalParameters[index], 1.0e-12,
                            "restored model parameter");
    }

    const alaitake::SequenceBatch batch =
        RequireResult(trainer.Data().ValidationBatch(0));
    const alaitake::Logits originalLogits =
        RequireResult(trainer.Model().Forward(batch.inputs));
    const alaitake::Logits restoredLogits =
        RequireResult(restored.Forward(batch.inputs));
    EXPECT_TENSORS_NEAR(restoredLogits.Values(), originalLogits.Values(),
                        1.0e-12, "restored model inference logits");
    const alaitake::NextTokenEvaluation restoredEvaluation =
        RequireResult(alaitake::EvaluateNextTokenPrediction(
            restored, trainer.Data()));
    ALAITAKE_EXPECT_NEAR(restoredEvaluation.loss, evaluation.loss, 1.0e-12);
    ALAITAKE_EXPECT_NEAR(restoredEvaluation.accuracy, evaluation.accuracy,
                         1.0e-12);
    ALAITAKE_EXPECT_EQ(restoredEvaluation.tokenCount, evaluation.tokenCount);

    alaitake::DataPipelineConfig noValidation = dataConfig;
    noValidation.validationFraction = 0.0;
    const alaitake::DataPipeline validationFree =
        MakeTrainingPipeline(dataset, tokenizer, noValidation);
    EXPECT_RESULT_CODE(
        alaitake::EvaluateNextTokenPrediction(restored, validationFree),
        alaitake::ErrorCode::InvalidArgument);
}

ALAITAKE_TEST_CASE(TrainerGradientClippingValidationAndConfigurationErrors) {
    const alaitake::TextDataset dataset = MakeTrainingDataset();
    const alaitake::Tokenizer tokenizer = MakeTrainingTokenizer();
    const alaitake::DataPipelineConfig dataConfig = TrainingDataConfig();

    {
        alaitake::TrainingConfig config = TrainingConfigFor(1);
        config.gradientClipNorm = 1.0e-6;
        alaitake::TrainingStepMetrics observed;
        bool observerCalled = false;
        alaitake::TrainingObserver observer =
            [&observed, &observerCalled](
                const alaitake::TrainingStepMetrics& metrics) {
                observed = metrics;
                observerCalled = true;
            };
        alaitake::Trainer trainer = RequireResult(alaitake::Trainer::Create(
            RequireResult(alaitake::ModelFactory::Create(
                TrainingModelConfig(), 31)),
            MakeTrainingPipeline(dataset, tokenizer, dataConfig), config,
            observer));
        RequireOk(trainer.Train());
        ALAITAKE_EXPECT_TRUE(observerCalled);
        ALAITAKE_EXPECT_TRUE(observed.gradientClipped);
        ALAITAKE_EXPECT_TRUE(observed.gradientNorm > config.gradientClipNorm);
        ALAITAKE_EXPECT_TRUE(observed.gradientScale < 1.0);
        ALAITAKE_EXPECT_TRUE(observed.gradientScale > 0.0);
        const std::string text = alaitake::FormatTrainingMetrics(observed);
        ALAITAKE_EXPECT_TRUE(text.find("clipped=true") != std::string::npos);
        RequireOk(trainer.SaveCheckpoint(
            (std::filesystem::temp_directory_path() /
             "alaitake-stage06-clipped-checkpoint.tmp")
                .string()));
        std::error_code error;
        std::filesystem::remove(
            std::filesystem::temp_directory_path() /
                "alaitake-stage06-clipped-checkpoint.tmp",
            error);
    }

    {
        alaitake::TrainingConfig invalid = TrainingConfigFor(16);
        invalid.totalSteps = 0;
        ALAITAKE_EXPECT_EQ(invalid.Validate().Code(),
                           alaitake::ErrorCode::InvalidArgument);

        invalid = TrainingConfigFor(16);
        invalid.gradientClipNorm = 0.0;
        ALAITAKE_EXPECT_EQ(invalid.Validate().Code(),
                           alaitake::ErrorCode::InvalidArgument);

        invalid = TrainingConfigFor(16);
        invalid.gradientClipNorm = std::numeric_limits<double>::quiet_NaN();
        ALAITAKE_EXPECT_EQ(invalid.Validate().Code(),
                           alaitake::ErrorCode::InvalidArgument);

        invalid = TrainingConfigFor(16);
        invalid.optimizer.learningRate = 0.0;
        ALAITAKE_EXPECT_EQ(invalid.Validate().Code(),
                           alaitake::ErrorCode::InvalidArgument);

        invalid = TrainingConfigFor(16);
        invalid.schedule.minimumLearningRate = 0.0;
        invalid.schedule.totalSteps = 2;
        invalid.totalSteps = 3;
        ALAITAKE_EXPECT_EQ(invalid.Validate().Code(),
                           alaitake::ErrorCode::InvalidArgument);
    }

    {
        alaitake::DataPipelineConfig longData = TrainingDataConfig();
        longData.sequenceLength = 16;
        EXPECT_RESULT_CODE(
            alaitake::Trainer::Create(
                RequireResult(alaitake::ModelFactory::Create(
                    TrainingModelConfig(), 23)),
                MakeTrainingPipeline(dataset, tokenizer, longData),
                TrainingConfigFor(1)),
            alaitake::ErrorCode::InvalidArgument);
    }

    {
        alaitake::ModelConfig tinyVocabulary = TrainingModelConfig();
        tinyVocabulary.vocabularySize = 8;
        EXPECT_RESULT_CODE(
            alaitake::Trainer::Create(
                RequireResult(
                    alaitake::ModelFactory::Create(tinyVocabulary, 23)),
                MakeTrainingPipeline(dataset, tokenizer, dataConfig),
                TrainingConfigFor(1)),
            alaitake::ErrorCode::OutOfRange);
    }

    {
        alaitake::DataPipelineConfig noValidation = TrainingDataConfig();
        noValidation.validationFraction = 0.0;
        alaitake::Trainer trainer = RequireResult(alaitake::Trainer::Create(
            RequireResult(alaitake::ModelFactory::Create(
                TrainingModelConfig(), 29)),
            MakeTrainingPipeline(dataset, tokenizer, noValidation),
            TrainingConfigFor(1)));
        EXPECT_RESULT_CODE(trainer.EvaluateValidationLoss(),
                           alaitake::ErrorCode::InvalidArgument);
    }
}

ALAITAKE_TEST_CASE(TrainerCheckpointsRestoreResumeAndReproduce) {
    const alaitake::TextDataset dataset = MakeTrainingDataset();
    const alaitake::Tokenizer tokenizer = MakeTrainingTokenizer();
    const alaitake::DataPipelineConfig dataConfig = TrainingDataConfig();
    const std::size_t trainingBatchCount =
        MakeTrainingPipeline(dataset, tokenizer, dataConfig)
            .TrainingBatchCount();
    TemporaryFile fullCheckpoint("alaitake-stage06-full.ckpt");
    TemporaryFile midCheckpoint("alaitake-stage06-mid.ckpt");
    TemporaryFile corruptedCheckpoint("alaitake-stage06-corrupted.ckpt");
    TemporaryFile truncatedCheckpoint("alaitake-stage06-truncated.ckpt");

    struct TrainingRun {
        std::vector<double> losses;
        double validationLoss = 0.0;
        alaitake::Checkpoint checkpoint;
        alaitake::AdamWState optimizerState;
    };

    const auto runFull = [&](std::size_t totalSteps) {
        TrainingRun run;
        alaitake::AlaitakeModel model = RequireResult(
            alaitake::ModelFactory::Create(TrainingModelConfig(),
                                           20261223));
        alaitake::Trainer trainer = RequireResult(alaitake::Trainer::Create(
            std::move(model),
            MakeTrainingPipeline(dataset, tokenizer, dataConfig),
            TrainingConfigFor(totalSteps)));
        RequireOk(trainer.Train());
        for (const alaitake::TrainingStepMetrics& metrics :
             trainer.History()) {
            run.losses.push_back(metrics.loss);
        }
        run.validationLoss =
            RequireResult(trainer.EvaluateValidationLoss());
        run.optimizerState = trainer.Optimizer().State();

        alaitake::Checkpoint checkpoint;
        checkpoint.modelConfig = trainer.Model().Configuration();
        for (const alaitake::Tensor* parameter :
             trainer.Model().ParameterTensors()) {
            checkpoint.parameters.push_back(*parameter);
        }
        checkpoint.optimizerState = run.optimizerState;
        checkpoint.globalStep = trainer.GlobalStep();
        run.checkpoint = std::move(checkpoint);
        return run;
    };

    const TrainingRun reference = runFull(16);
    const TrainingRun repeated = runFull(16);
    ALAITAKE_EXPECT_EQ(reference.losses.size(), std::size_t{16});
    ALAITAKE_EXPECT_EQ(repeated.losses.size(), reference.losses.size());
    for (std::size_t index = 0; index < reference.losses.size(); ++index) {
        ALAITAKE_EXPECT_NEAR(repeated.losses[index], reference.losses[index],
                             1.0e-12);
    }
    ALAITAKE_EXPECT_NEAR(repeated.validationLoss, reference.validationLoss,
                         1.0e-12);

    for (std::size_t index = 0; index < reference.checkpoint.parameters.size();
         ++index) {
        EXPECT_TENSORS_NEAR(reference.checkpoint.parameters[index],
                            repeated.checkpoint.parameters[index], 1.0e-12,
                            "deterministic model parameters");
    }

    {
        RequireOk(reference.checkpoint.Save(fullCheckpoint.Path()));
        const alaitake::Checkpoint loaded =
            RequireResult(alaitake::Checkpoint::Load(fullCheckpoint.Path()));
        ALAITAKE_EXPECT_EQ(loaded.globalStep, std::size_t{16});
        ALAITAKE_EXPECT_EQ(loaded.modelConfig.vocabularySize,
                           reference.checkpoint.modelConfig.vocabularySize);
        ALAITAKE_EXPECT_EQ(loaded.modelConfig.embeddingDimension,
                           reference.checkpoint.modelConfig.embeddingDimension);
        ALAITAKE_EXPECT_EQ(loaded.modelConfig.transformerLayers,
                           reference.checkpoint.modelConfig.transformerLayers);
        ALAITAKE_EXPECT_EQ(loaded.modelConfig.attentionHeadCount,
                           reference.checkpoint.modelConfig.attentionHeadCount);
        ALAITAKE_EXPECT_EQ(
            loaded.modelConfig.feedForwardDimension,
            reference.checkpoint.modelConfig.feedForwardDimension);
        ALAITAKE_EXPECT_EQ(loaded.modelConfig.contextLength,
                           reference.checkpoint.modelConfig.contextLength);
        ALAITAKE_EXPECT_EQ(loaded.modelConfig.dataType,
                           reference.checkpoint.modelConfig.dataType);
        ALAITAKE_EXPECT_EQ(loaded.modelConfig.positionalEncoding,
                           reference.checkpoint.modelConfig.positionalEncoding);
        ALAITAKE_EXPECT_EQ(
            loaded.modelConfig.feedForwardActivation,
            reference.checkpoint.modelConfig.feedForwardActivation);
        ALAITAKE_EXPECT_EQ(loaded.modelConfig.layerNormEpsilon,
                           reference.checkpoint.modelConfig.layerNormEpsilon);
        ALAITAKE_EXPECT_EQ(
            loaded.modelConfig.initializationStandardDeviation,
            reference.checkpoint.modelConfig.initializationStandardDeviation);
        ALAITAKE_EXPECT_EQ(loaded.parameters.size(),
                           reference.checkpoint.parameters.size());
        for (std::size_t index = 0; index < loaded.parameters.size();
             ++index) {
            EXPECT_TENSORS_NEAR(loaded.parameters[index],
                                reference.checkpoint.parameters[index], 1.0e-15,
                                "checkpoint parameter round trip");
        }
        ALAITAKE_EXPECT_EQ(loaded.optimizerState.stepCount,
                           reference.optimizerState.stepCount);
        ALAITAKE_EXPECT_EQ(loaded.optimizerState.firstMoments.size(),
                           reference.optimizerState.firstMoments.size());
        ALAITAKE_EXPECT_EQ(loaded.optimizerState.secondMoments.size(),
                           reference.optimizerState.secondMoments.size());
        ALAITAKE_EXPECT_EQ(loaded.optimizerState.parameterStepCounts,
                           reference.optimizerState.parameterStepCounts);
        ALAITAKE_EXPECT_EQ(loaded.optimizerState.config.learningRate,
                           reference.optimizerState.config.learningRate);
        ALAITAKE_EXPECT_EQ(loaded.optimizerState.config.weightDecay,
                           reference.optimizerState.config.weightDecay);
        for (std::size_t index = 0;
             index < loaded.optimizerState.firstMoments.size(); ++index) {
            EXPECT_TENSORS_NEAR(loaded.optimizerState.firstMoments[index],
                                reference.optimizerState.firstMoments[index],
                                1.0e-15, "checkpoint first moment");
            EXPECT_TENSORS_NEAR(loaded.optimizerState.secondMoments[index],
                                reference.optimizerState.secondMoments[index],
                                1.0e-15, "checkpoint second moment");
        }

        alaitake::Trainer restored = RequireResult(alaitake::Trainer::Resume(
            fullCheckpoint.Path(),
            MakeTrainingPipeline(dataset, tokenizer, dataConfig),
            TrainingConfigFor(16)));
        ALAITAKE_EXPECT_EQ(restored.GlobalStep(), std::size_t{16});
        ALAITAKE_EXPECT_NEAR(RequireResult(restored.EvaluateValidationLoss()),
                             reference.validationLoss, 1.0e-12);
        RequireOk(restored.Train());
        ALAITAKE_EXPECT_EQ(restored.GlobalStep(), std::size_t{16});
        ALAITAKE_EXPECT_TRUE(restored.History().empty());
    }

    {
        alaitake::AlaitakeModel model = RequireResult(
            alaitake::ModelFactory::Create(TrainingModelConfig(),
                                           20261223));
        alaitake::Trainer first = RequireResult(alaitake::Trainer::Create(
            std::move(model),
            MakeTrainingPipeline(dataset, tokenizer, dataConfig),
            TrainingConfigFor(8)));
        RequireOk(first.Train());
        RequireOk(first.SaveCheckpoint(midCheckpoint.Path()));

        std::vector<alaitake::TrainingStepMetrics> resumedMetrics;
        alaitake::TrainingObserver observer =
            [&resumedMetrics](
                const alaitake::TrainingStepMetrics& metrics) {
                resumedMetrics.push_back(metrics);
            };
        alaitake::Trainer resumed = RequireResult(alaitake::Trainer::Resume(
            midCheckpoint.Path(),
            MakeTrainingPipeline(dataset, tokenizer, dataConfig),
            TrainingConfigFor(16), observer));
        ALAITAKE_EXPECT_EQ(resumed.GlobalStep(), std::size_t{8});
        ALAITAKE_EXPECT_EQ(resumed.Optimizer().StepCount(), std::size_t{8});
        RequireOk(resumed.Train());
        ALAITAKE_EXPECT_EQ(resumed.GlobalStep(), std::size_t{16});
        ALAITAKE_EXPECT_EQ(resumed.History().size(), std::size_t{8});
        ALAITAKE_EXPECT_EQ(resumedMetrics.size(), std::size_t{8});

        for (std::size_t index = 0; index < resumed.History().size(); ++index) {
            const std::size_t referenceIndex = index + 8U;
            ALAITAKE_EXPECT_EQ(resumed.History()[index].step,
                               referenceIndex + 1U);
            ALAITAKE_EXPECT_EQ(resumed.History()[index].epoch,
                               referenceIndex / trainingBatchCount);
            ALAITAKE_EXPECT_EQ(resumed.History()[index].batchIndex,
                               referenceIndex % trainingBatchCount);
            ALAITAKE_EXPECT_NEAR(resumed.History()[index].loss,
                                 reference.losses[referenceIndex], 1.0e-12);
            ALAITAKE_EXPECT_NEAR(resumedMetrics[index].loss,
                                 reference.losses[referenceIndex], 1.0e-12);
        }
        ALAITAKE_EXPECT_NEAR(RequireResult(resumed.EvaluateValidationLoss()),
                             reference.validationLoss, 1.0e-12);

        const std::vector<const alaitake::Tensor*> resumedParameters =
            resumed.Model().ParameterTensors();
        ALAITAKE_EXPECT_EQ(resumedParameters.size(),
                           reference.checkpoint.parameters.size());
        for (std::size_t index = 0; index < resumedParameters.size();
             ++index) {
            EXPECT_TENSORS_NEAR(*resumedParameters[index],
                                reference.checkpoint.parameters[index],
                                1.0e-12, "resumed parameter equivalence");
        }
    }

    {
        const std::string original = ReadFile(fullCheckpoint.Path());
        std::string corrupted = original;
        corrupted[corrupted.size() / 2U] =
            static_cast<char>(static_cast<unsigned char>(
                                  corrupted[corrupted.size() / 2U]) ^
                              0x5AU);
        WriteFile(corruptedCheckpoint.Path(), corrupted);
        EXPECT_RESULT_CODE(
            alaitake::Checkpoint::Load(corruptedCheckpoint.Path()),
            alaitake::ErrorCode::InvalidArgument);

        WriteFile(truncatedCheckpoint.Path(),
                  std::string_view(original).substr(0, original.size() / 2U));
        EXPECT_RESULT_CODE(
            alaitake::Checkpoint::Load(truncatedCheckpoint.Path()),
            alaitake::ErrorCode::InvalidArgument);

        const std::string missing =
            (std::filesystem::temp_directory_path() /
             "alaitake-stage06-missing-checkpoint.ckpt")
                .string();
        EXPECT_RESULT_CODE(alaitake::Checkpoint::Load(missing),
                           alaitake::ErrorCode::IoFailure);
        ALAITAKE_EXPECT_EQ(
            reference.checkpoint.Save("").Code(),
            alaitake::ErrorCode::InvalidArgument);
        // A failed replacement must leave the existing destination intact.
        TemporaryFile destination("alaitake-stage06-existing-directory");
        std::filesystem::create_directory(destination.Path());
        ALAITAKE_EXPECT_EQ(reference.checkpoint.Save(destination.Path()).Code(),
                           alaitake::ErrorCode::IoFailure);
        ALAITAKE_EXPECT_TRUE(std::filesystem::is_directory(destination.Path()));
    }

    {
        alaitake::ModelConfig config;
        config.vocabularySize = 6;
        config.embeddingDimension = 4;
        config.transformerLayers = 1;
        config.attentionHeadCount = 2;
        config.feedForwardDimension = 8;
        config.contextLength = 4;
        config.layerNormEpsilon = 1.0e-5;
        config.initializationStandardDeviation = 0.1;
        config.dataType = alaitake::DataType::Float32;
        config.positionalEncoding =
            alaitake::PositionalEncodingType::LearnedAbsolute;
        config.feedForwardActivation = alaitake::ActivationType::Gelu;
        alaitake::AlaitakeModel model =
            RequireResult(alaitake::ModelFactory::Create(config, 41));
        alaitake::Checkpoint checkpoint;
        checkpoint.modelConfig = config;
        for (const alaitake::Tensor* parameter : model.ParameterTensors()) {
            checkpoint.parameters.push_back(*parameter);
        }
        checkpoint.optimizerState.config = alaitake::AdamWConfig{};
        checkpoint.optimizerState.stepCount = 0;
        for (const alaitake::Tensor* parameter : model.ParameterTensors()) {
            checkpoint.optimizerState.firstMoments.push_back(
                alaitake::Tensor::Zeros(
                    alaitake::DataType::Float32, parameter->Shape())
                    .Value());
            checkpoint.optimizerState.secondMoments.push_back(
                alaitake::Tensor::Zeros(
                    alaitake::DataType::Float32, parameter->Shape())
                    .Value());
            checkpoint.optimizerState.parameterStepCounts.push_back(0);
        }
        checkpoint.globalStep = 0;
        TemporaryFile floatCheckpoint("alaitake-stage06-float32.ckpt");
        RequireOk(checkpoint.Save(floatCheckpoint.Path()));
        const alaitake::Checkpoint loaded = RequireResult(
            alaitake::Checkpoint::Load(floatCheckpoint.Path()));
        ALAITAKE_EXPECT_EQ(loaded.modelConfig.dataType,
                           alaitake::DataType::Float32);
        ALAITAKE_EXPECT_EQ(loaded.parameters.size(),
                           checkpoint.parameters.size());
        for (std::size_t index = 0; index < loaded.parameters.size();
             ++index) {
            const alaitake::Tensor& actual = loaded.parameters[index];
            const alaitake::Tensor& expected = checkpoint.parameters[index];
            ALAITAKE_EXPECT_EQ(actual.Type(), alaitake::DataType::Float32);
            ALAITAKE_EXPECT_TRUE(actual.Shape() == expected.Shape());
            const float* actualData = actual.Data<float>();
            const float* expectedData = expected.Data<float>();
            for (std::size_t element = 0; element < actual.NumElements();
                 ++element) {
                ALAITAKE_EXPECT_EQ(actualData[element],
                                   expectedData[element]);
            }
        }
    }
}
