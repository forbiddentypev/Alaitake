#include "Core/Numerical/DataType.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Numerical/TensorShape.h"
#include "Core/Result.h"
#include "Core/Status.h"
#include "Model/AlaitakeModel.h"
#include "Model/Inference/KeyValueCache.h"
#include "Model/ModelConfig.h"
#include "Model/ModelFactory.h"
#include "Model/Output/Logits.h"
#include "Model/Tokenization/Tokenizer.h"
#include "Runtime/Core/RuntimeTypes.h"
#include "Runtime/Generation/TokenSampler.h"
#include "Runtime/Inference/InferenceEngine.h"
#include "Runtime/Memory/ProcessMemory.h"
#include "Runtime/Memory/RuntimeMemory.h"
#include "Runtime/ModelLoader/RuntimeModelLoader.h"
#include "Runtime/Quantization/Int8WeightQuantization.h"
#include "Runtime/Quantization/QuantizedModelFile.h"
#include "Tests/TestHarness.h"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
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
void ExpectFailure(const alaitake::Result<T>& result,
                   alaitake::ErrorCode code) {
    ALAITAKE_EXPECT_FALSE(result.IsOk());
    if (!result.IsOk()) {
        ALAITAKE_EXPECT_EQ(result.Error().Code(), code);
    }
}

template <typename T>
alaitake::Tensor MakeTensor(
    std::initializer_list<std::size_t> dimensions,
    std::initializer_list<T> values) {
    alaitake::Result<alaitake::TensorShape> shape =
        alaitake::TensorShape::Create(dimensions);
    if (!shape) {
        throw std::runtime_error("Test setup failed: " +
                                 shape.Error().ToString());
    }
    alaitake::Result<alaitake::Tensor> tensor =
        alaitake::Tensor::Zeros(alaitake::DataTypeOf<T>(),
                                shape.Value());
    if (!tensor) {
        throw std::runtime_error("Test setup failed: " +
                                 tensor.Error().ToString());
    }
    if (tensor.Value().NumElements() != values.size()) {
        throw std::runtime_error("Test setup failed: value count mismatch");
    }
    T* data = tensor.Value().Data<T>();
    std::size_t index = 0U;
    for (const T value : values) {
        data[index] = value;
        ++index;
    }
    return std::move(tensor).Value();
}

alaitake::ModelConfig TinyConfig() {
    alaitake::ModelConfig config;
    config.vocabularySize = 260U;
    config.embeddingDimension = 8U;
    config.transformerLayers = 1U;
    config.attentionHeadCount = 2U;
    config.feedForwardDimension = 16U;
    config.contextLength = 5U;
    config.layerNormEpsilon = 1.0e-5;
    config.initializationStandardDeviation = 0.05;
    config.dataType = alaitake::DataType::Float32;
    config.positionalEncoding =
        alaitake::PositionalEncodingType::LearnedAbsolute;
    config.feedForwardActivation = alaitake::ActivationType::Gelu;
    return config;
}

class BinaryWriter {
public:
    void WriteU8(std::uint8_t value) {
        mBytes.push_back(value);
    }

    void WriteU32(std::uint32_t value) {
        for (std::size_t shift = 0U; shift < 32U; shift += 8U) {
            mBytes.push_back(static_cast<std::uint8_t>(
                (value >> shift) & 0xFFU));
        }
    }

    void WriteU64(std::uint64_t value) {
        for (std::size_t shift = 0U; shift < 64U; shift += 8U) {
            mBytes.push_back(static_cast<std::uint8_t>(
                (value >> shift) & 0xFFU));
        }
    }

    void WriteF64(double value) {
        WriteU64(std::bit_cast<std::uint64_t>(value));
    }

    void WriteBytes(std::string_view bytes) {
        for (const char character : bytes) {
            mBytes.push_back(static_cast<std::uint8_t>(character));
        }
    }

    std::vector<std::uint8_t>& Bytes() noexcept {
        return mBytes;
    }

private:
    std::vector<std::uint8_t> mBytes;
};

void WriteTensor(BinaryWriter& writer, const alaitake::Tensor& tensor) {
    writer.WriteU8(static_cast<std::uint8_t>(tensor.Type()));
    writer.WriteU8(static_cast<std::uint8_t>(tensor.Shape().Rank()));
    for (std::size_t axis = 0U; axis < tensor.Shape().Rank(); ++axis) {
        writer.WriteU64(
            static_cast<std::uint64_t>(tensor.Shape().Dimension(axis)));
    }
    if (tensor.IsTyped<float>()) {
        const float* data = tensor.Data<float>();
        for (std::size_t index = 0U; index < tensor.NumElements(); ++index) {
            writer.WriteU32(std::bit_cast<std::uint32_t>(data[index]));
        }
        return;
    }
    const double* data = tensor.Data<double>();
    for (std::size_t index = 0U; index < tensor.NumElements(); ++index) {
        writer.WriteU64(std::bit_cast<std::uint64_t>(data[index]));
    }
}

std::vector<std::uint8_t> BuildCheckpointBytes(
    const alaitake::AlaitakeModel& model,
    std::uint64_t globalStep) {
    BinaryWriter writer;
    writer.WriteBytes("ALAITAKE-CHECKPOINT");
    writer.WriteU32(1U);
    const alaitake::ModelConfig& config = model.Configuration();
    writer.WriteU64(static_cast<std::uint64_t>(config.vocabularySize));
    writer.WriteU64(static_cast<std::uint64_t>(config.embeddingDimension));
    writer.WriteU64(static_cast<std::uint64_t>(config.transformerLayers));
    writer.WriteU64(static_cast<std::uint64_t>(config.attentionHeadCount));
    writer.WriteU64(static_cast<std::uint64_t>(config.feedForwardDimension));
    writer.WriteU64(static_cast<std::uint64_t>(config.contextLength));
    writer.WriteF64(config.layerNormEpsilon);
    writer.WriteF64(config.initializationStandardDeviation);
    writer.WriteU32(static_cast<std::uint32_t>(config.dataType));
    writer.WriteU32(static_cast<std::uint32_t>(config.positionalEncoding));
    writer.WriteU32(static_cast<std::uint32_t>(config.feedForwardActivation));

    const std::vector<const alaitake::Tensor*> parameters =
        model.ParameterTensors();
    writer.WriteU64(static_cast<std::uint64_t>(parameters.size()));
    for (const alaitake::Tensor* parameter : parameters) {
        WriteTensor(writer, *parameter);
    }

    // Minimal valid AdamW state.
    writer.WriteF64(0.001);
    writer.WriteF64(0.9);
    writer.WriteF64(0.999);
    writer.WriteF64(1.0e-8);
    writer.WriteF64(0.01);
    writer.WriteU64(0U);
    writer.WriteU64(static_cast<std::uint64_t>(parameters.size()));
    for (const alaitake::Tensor* parameter : parameters) {
        const alaitake::Result<alaitake::Tensor> zeros = alaitake::Tensor::Zeros(
            parameter->Type(), parameter->Shape());
        const alaitake::Tensor zeroTensor = RequireResult(
            alaitake::Tensor::Zeros(parameter->Type(), parameter->Shape()));
        ALAITAKE_EXPECT_TRUE(zeros.IsOk());
        WriteTensor(writer, zeroTensor);
        WriteTensor(writer, zeroTensor);
        writer.WriteU64(0U);
    }
    writer.WriteU64(globalStep);

    std::uint64_t checksum = 14695981039346656037ULL;
    for (const std::uint8_t byte : writer.Bytes()) {
        checksum ^= static_cast<std::uint64_t>(byte);
        checksum *= 1099511628211ULL;
    }
    writer.WriteU64(checksum);
    return writer.Bytes();
}

class TemporaryFile {
public:
    explicit TemporaryFile(const std::string& suffix) {
        static std::uint64_t counter = 0U;
        const std::filesystem::path path =
            std::filesystem::temp_directory_path() /
            ("alaitake-runtime-test-" + std::to_string(counter++) + suffix);
        mPath = path.string();
    }

    ~TemporaryFile() {
        std::error_code error;
        std::filesystem::remove(mPath, error);
    }

    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    const std::string& Path() const noexcept {
        return mPath;
    }

    void Write(const std::vector<std::uint8_t>& bytes) const {
        std::ofstream file(mPath, std::ios::binary | std::ios::trunc);
        if (!file) {
            throw std::runtime_error("Test setup failed: cannot open temp file");
        }
        file.write(reinterpret_cast<const char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
        if (!file) {
            throw std::runtime_error("Test setup failed: cannot write temp file");
        }
    }

private:
    std::string mPath;
};

alaitake::Tokenizer CreateByteTokenizer() {
    alaitake::TokenizerTrainingOptions options;
    options.vocabularySize = 260U;
    options.minimumPairFrequency = 2U;
    return RequireResult(
        alaitake::Tokenizer::TrainByteLevelBpe("tiny fixture text", options));
}

void SaveTokenizer(const alaitake::Tokenizer& tokenizer,
                   const std::string& path) {
    RequireOk(tokenizer.Save(path));
}

std::vector<double> FlattenLogits(const alaitake::Logits& logits) {
    const alaitake::Tensor& values = logits.Values();
    std::vector<double> result;
    result.reserve(values.NumElements());
    if (values.IsTyped<float>()) {
        const float* data = values.Data<float>();
        for (std::size_t index = 0U; index < values.NumElements(); ++index) {
            result.push_back(static_cast<double>(data[index]));
        }
        return result;
    }
    const double* data = values.Data<double>();
    for (std::size_t index = 0U; index < values.NumElements(); ++index) {
        result.push_back(data[index]);
    }
    return result;
}

alaitake::TokenId GreedyRegularToken(const alaitake::Tensor& logits,
                                     std::size_t rowOffset,
                                     std::size_t vocabularySize) {
    std::size_t best = alaitake::SpecialTokenCount;
    double bestValue = logits.IsTyped<float>()
                           ? static_cast<double>(
                                 logits.Data<float>()[rowOffset + best])
                           : logits.Data<double>()[rowOffset + best];
    for (std::size_t token = alaitake::SpecialTokenCount + 1U;
         token < vocabularySize; ++token) {
        const double value =
            logits.IsTyped<float>()
                ? static_cast<double>(logits.Data<float>()[rowOffset + token])
                : logits.Data<double>()[rowOffset + token];
        if (value > bestValue) {
            bestValue = value;
            best = token;
        }
    }
    return static_cast<alaitake::TokenId>(best);
}

}  // namespace

ALAITAKE_TEST_CASE(NextTokenProjectionMatchesFullCachedForward) {
    for (const auto type : {alaitake::DataType::Float32, alaitake::DataType::Float64}) {
        alaitake::ModelConfig config = TinyConfig();
        config.dataType = type;
        auto model = RequireResult(alaitake::ModelFactory::Create(config, 13U));
        auto fullCache = RequireResult(alaitake::KeyValueCache::Create(config));
        auto nextCache = RequireResult(alaitake::KeyValueCache::Create(config));
        const auto tokens = MakeTensor<std::int32_t>({1, 3}, {1, 4, 7});
        const auto full = RequireResult(model.ForwardWithCache(tokens, fullCache));
        const auto next = RequireResult(model.ForwardNextTokenWithCache(tokens, nextCache));
        ALAITAKE_EXPECT_EQ(next.SequenceLength(), std::size_t{1});
        ALAITAKE_EXPECT_EQ(nextCache.Position(), std::size_t{3});
        const auto fullValues = FlattenLogits(full);
        const auto nextValues = FlattenLogits(next);
        const std::size_t offset = 2U * config.vocabularySize;
        for (std::size_t i = 0U; i < nextValues.size(); ++i)
            ALAITAKE_EXPECT_EQ(nextValues[i], fullValues[offset + i]);
        const auto step = MakeTensor<std::int32_t>({1, 1}, {2});
        const auto fullStep = FlattenLogits(RequireResult(model.ForwardWithCache(step, fullCache)));
        const auto nextStep = FlattenLogits(RequireResult(model.ForwardNextTokenWithCache(step, nextCache)));
        ALAITAKE_EXPECT_TRUE(fullStep == nextStep);
    }
}

ALAITAKE_TEST_CASE(RepeatedGenerationRemainsDeterministic) {
    const auto config = TinyConfig();
    auto model = RequireResult(alaitake::ModelFactory::Create(config, 71U));
    TemporaryFile checkpoint(".ckpt");
    checkpoint.Write(BuildCheckpointBytes(model, 0U));
    auto tokenizer = CreateByteTokenizer();
    TemporaryFile tokenizerFile(".ala");
    SaveTokenizer(tokenizer, tokenizerFile.Path());
    auto engine = RequireResult(alaitake::InferenceEngine::Load(
        checkpoint.Path(), tokenizerFile.Path()));
    alaitake::GenerationOptions options;
    options.maxNewTokens = 3U;
    options.temperature = 0.8;
    options.seed = 17U;
    const auto reference = RequireResult(engine.Generate("abc", options));
    for (std::size_t run = 0U; run < 150U; ++run) {
        const auto result = RequireResult(engine.Generate("abc", options));
        ALAITAKE_EXPECT_TRUE(result.generatedTokenIds == reference.generatedTokenIds);
        ALAITAKE_EXPECT_EQ(result.stopReason, reference.stopReason);
    }
}

ALAITAKE_TEST_CASE(QuantizedModelFileRoundTripsAndHonorsLimits) {
    for (const auto type : {alaitake::DataType::Float32, alaitake::DataType::Float64}) {
        auto config = TinyConfig();
        config.dataType = type;
        auto model = RequireResult(alaitake::ModelFactory::Create(config, 42U));
        alaitake::LoadedModelInfo info;
        info.configuration = config;
        info.globalStep = 123U;
        alaitake::LoadedModel original{std::move(model), info};
        TemporaryFile file(".q8");
        RequireOk(alaitake::SaveQuantizedModel(original, file.Path()));
        ALAITAKE_EXPECT_TRUE(alaitake::IsQuantizedModelFile(file.Path()));
        ALAITAKE_EXPECT_FALSE(alaitake::SaveQuantizedModel(original, file.Path()).IsOk());
        auto loaded = RequireResult(alaitake::RuntimeModelLoader::LoadCheckpoint(file.Path()));
        ALAITAKE_EXPECT_EQ(loaded.info.globalStep, std::uint64_t{123});
        const auto before = original.model.ParameterTensors();
        const auto after = loaded.model.ParameterTensors();
        ALAITAKE_EXPECT_EQ(before.size(), after.size());
        for (std::size_t i = 0U; i < before.size(); ++i) {
            ALAITAKE_EXPECT_TRUE(before[i]->Shape() == after[i]->Shape());
            if (before[i]->Shape().Rank() == 2U) {
                const auto quantized = RequireResult(alaitake::QuantizeMatrixInt8PerRow(*before[i]));
                const auto restored = RequireResult(alaitake::DequantizeMatrixInt8(quantized));
                const auto error = RequireResult(alaitake::EvaluateQuantizationError(restored, *after[i]));
                ALAITAKE_EXPECT_EQ(error.maximumAbsoluteError, 0.0);
            } else {
                const auto error = RequireResult(alaitake::EvaluateQuantizationError(*before[i], *after[i]));
                ALAITAKE_EXPECT_EQ(error.maximumAbsoluteError, 0.0);
            }
        }
        alaitake::RuntimeLimits limits;
        limits.maximumCheckpointBytes = 8U;
        ExpectFailure(alaitake::RuntimeModelLoader::LoadCheckpoint(file.Path(), limits),
                      alaitake::ErrorCode::OutOfMemory);
        limits = {};
        limits.maximumMemoryBytes = 1U;
        ExpectFailure(alaitake::RuntimeModelLoader::LoadCheckpoint(file.Path(), limits),
                      alaitake::ErrorCode::OutOfMemory);
        {
            std::fstream bytes(file.Path(), std::ios::binary | std::ios::in | std::ios::out);
            bytes.seekg(-1, std::ios::end);
            const int last = bytes.get();
            bytes.seekp(-1, std::ios::end);
            bytes.put(static_cast<char>(last ^ 1));
        }
        ExpectFailure(alaitake::RuntimeModelLoader::LoadCheckpoint(file.Path()),
                      alaitake::ErrorCode::InvalidArgument);
        std::filesystem::resize_file(file.Path(), 12U);
        ExpectFailure(alaitake::RuntimeModelLoader::LoadCheckpoint(file.Path()),
                      alaitake::ErrorCode::InvalidArgument);
    }
}

ALAITAKE_TEST_CASE(CachedForwardMatchesFullForward) {
    alaitake::ModelConfig config;
    config.vocabularySize = 16U;
    config.embeddingDimension = 8U;
    config.transformerLayers = 2U;
    config.attentionHeadCount = 2U;
    config.feedForwardDimension = 12U;
    config.contextLength = 6U;
    config.dataType = alaitake::DataType::Float64;
    config.feedForwardActivation = alaitake::ActivationType::Relu;

    alaitake::AlaitakeModel model =
        RequireResult(alaitake::ModelFactory::Create(config, 17U));
    const alaitake::Tensor allTokens =
        MakeTensor<std::int32_t>({1, 6}, {1, 4, 7, 2, 9, 3});
    const alaitake::Logits full =
        RequireResult(model.Forward(allTokens));
    const std::vector<double> fullValues = FlattenLogits(full);

    alaitake::KeyValueCache cache =
        RequireResult(alaitake::KeyValueCache::Create(config, 6U));
    ALAITAKE_EXPECT_EQ(cache.Capacity(), std::size_t{6});
    ALAITAKE_EXPECT_EQ(cache.Position(), std::size_t{0});
    ALAITAKE_EXPECT_EQ(cache.MemoryBytes(),
                       std::size_t{2U * 2U * 6U * 8U * sizeof(double)});

    const alaitake::Logits first = RequireResult(model.ForwardWithCache(
        MakeTensor<std::int32_t>({1, 2}, {1, 4}), cache));
    ALAITAKE_EXPECT_EQ(cache.Position(), std::size_t{2});
    ALAITAKE_EXPECT_EQ(first.SequenceLength(), std::size_t{2});

    const alaitake::Logits second = RequireResult(
        model.ForwardWithCache(MakeTensor<std::int32_t>({1, 1}, {7}), cache));
    ALAITAKE_EXPECT_EQ(cache.Position(), std::size_t{3});
    const alaitake::Logits third = RequireResult(model.ForwardWithCache(
        MakeTensor<std::int32_t>({1, 3}, {2, 9, 3}), cache));
    ALAITAKE_EXPECT_EQ(cache.Position(), std::size_t{6});
    ALAITAKE_EXPECT_EQ(cache.Remaining(), std::size_t{0});

    std::vector<double> incremental = FlattenLogits(first);
    const std::vector<double> secondValues = FlattenLogits(second);
    incremental.insert(incremental.end(), secondValues.begin(),
                       secondValues.end());
    const std::vector<double> thirdValues = FlattenLogits(third);
    incremental.insert(incremental.end(), thirdValues.begin(),
                       thirdValues.end());
    ALAITAKE_EXPECT_EQ(incremental.size(), fullValues.size());
    for (std::size_t index = 0U; index < fullValues.size(); ++index) {
        ALAITAKE_EXPECT_NEAR(incremental[index], fullValues[index], 1.0e-12);
    }

    // Out-of-range tokens and overflow fail without advancing the cache.
    alaitake::KeyValueCache shortCache =
        RequireResult(alaitake::KeyValueCache::Create(config, 2U));
    ExpectFailure(model.ForwardWithCache(
                      MakeTensor<std::int32_t>({1, 1}, {16}), shortCache),
                  alaitake::ErrorCode::OutOfRange);
    ALAITAKE_EXPECT_EQ(shortCache.Position(), std::size_t{0});
    ExpectFailure(model.ForwardWithCache(
                      MakeTensor<std::int32_t>({1, 3}, {1, 2, 3}), shortCache),
                  alaitake::ErrorCode::InvalidArgument);
    ExpectFailure(model.ForwardWithCache(
                      MakeTensor<std::int32_t>({2, 1}, {1, 2}), shortCache),
                  alaitake::ErrorCode::InvalidArgument);
    RequireOk(alaitake::Status::Ok());
    shortCache.Reset();
    ALAITAKE_EXPECT_EQ(shortCache.Position(), std::size_t{0});

    ExpectFailure(alaitake::KeyValueCache::Create(config, 0U),
                  alaitake::ErrorCode::InvalidArgument);
    ExpectFailure(alaitake::KeyValueCache::Create(config, 7U),
                  alaitake::ErrorCode::InvalidArgument);

    alaitake::KeyValueCache otherCache =
        RequireResult(alaitake::KeyValueCache::Create(config, 3U));
    alaitake::ModelConfig threeLayerConfig = config;
    threeLayerConfig.transformerLayers = 3U;
    alaitake::AlaitakeModel otherModel =
        RequireResult(alaitake::ModelFactory::Create(threeLayerConfig, 11U));
    ExpectFailure(otherModel.ForwardWithCache(
                      MakeTensor<std::int32_t>({1, 1}, {1}), otherCache),
                  alaitake::ErrorCode::InvalidArgument);

    // Reusing a reset cache reproduces the initial logits.
    cache.Reset();
    const alaitake::Logits reused = RequireResult(
        model.ForwardWithCache(allTokens, cache));
    ALAITAKE_EXPECT_EQ(cache.Position(), std::size_t{6});
    const std::vector<double> reusedValues = FlattenLogits(reused);
    for (std::size_t index = 0U; index < fullValues.size(); ++index) {
        ALAITAKE_EXPECT_NEAR(reusedValues[index], fullValues[index], 1.0e-12);
    }
}

ALAITAKE_TEST_CASE(CheckpointLoaderRestoresModelIndependently) {
    const alaitake::ModelConfig config = TinyConfig();
    const alaitake::AlaitakeModel original =
        RequireResult(alaitake::ModelFactory::Create(config, 23U));
    const std::vector<std::uint8_t> bytes =
        BuildCheckpointBytes(original, 42U);

    TemporaryFile checkpoint(".ckpt");
    checkpoint.Write(bytes);
    const alaitake::LoadedModel loaded = RequireResult(
        alaitake::RuntimeModelLoader::LoadCheckpoint(checkpoint.Path()));
    ALAITAKE_EXPECT_EQ(loaded.info.globalStep, std::uint64_t{42});
    ALAITAKE_EXPECT_EQ(loaded.info.parameterCount,
                       original.ParameterCount());
    ALAITAKE_EXPECT_EQ(loaded.info.checkpointBytes, bytes.size());
    ALAITAKE_EXPECT_EQ(loaded.info.configuration.vocabularySize,
                       config.vocabularySize);
    ALAITAKE_EXPECT_EQ(loaded.info.configuration.contextLength,
                       config.contextLength);

    const alaitake::Tensor input =
        MakeTensor<std::int32_t>({1, 4}, {65, 66, 67, 68});
    const alaitake::Logits expected =
        RequireResult(original.Forward(input));
    const alaitake::Logits actual =
        RequireResult(loaded.model.Forward(input));
    const std::vector<double> expectedValues = FlattenLogits(expected);
    const std::vector<double> actualValues = FlattenLogits(actual);
    ALAITAKE_EXPECT_EQ(expectedValues.size(), actualValues.size());
    for (std::size_t index = 0U; index < expectedValues.size(); ++index) {
        ALAITAKE_EXPECT_EQ(actualValues[index], expectedValues[index]);
    }

    alaitake::RuntimeLimits limits;
    const alaitake::RuntimeMemoryPlan plan = RequireResult(
        alaitake::PlanInferenceMemory(config, limits));
    ALAITAKE_EXPECT_EQ(loaded.info.parameterBytes, plan.parameterBytes);
    ALAITAKE_EXPECT_TRUE(plan.keyValueCacheBytes > 0U);
    ALAITAKE_EXPECT_TRUE(plan.workspaceBytesEstimate > 0U);
    ALAITAKE_EXPECT_EQ(plan.TotalBytes(),
                       plan.parameterBytes + plan.keyValueCacheBytes +
                           plan.workspaceBytesEstimate);

    alaitake::RuntimeLimits lowMemoryLimits;
    lowMemoryLimits.maximumMemoryBytes = plan.TotalBytes() - 1U;
    ExpectFailure(alaitake::RuntimeModelLoader::LoadCheckpoint(
                      checkpoint.Path(), lowMemoryLimits),
                  alaitake::ErrorCode::OutOfMemory);
    alaitake::RuntimeLimits exactMemoryLimits;
    exactMemoryLimits.maximumMemoryBytes = plan.TotalBytes();
    ALAITAKE_EXPECT_TRUE(
        alaitake::RuntimeModelLoader::LoadCheckpoint(
            checkpoint.Path(), exactMemoryLimits)
            .IsOk());

    alaitake::RuntimeLimits fileLimit;
    fileLimit.maximumCheckpointBytes = bytes.size() - 1U;
    ExpectFailure(alaitake::RuntimeModelLoader::LoadCheckpoint(
                      checkpoint.Path(), fileLimit),
                  alaitake::ErrorCode::OutOfMemory);

    alaitake::RuntimeLimits zeroLimits;
    zeroLimits.maximumMemoryBytes = 0U;
    ExpectFailure(alaitake::RuntimeModelLoader::LoadCheckpoint(
                      checkpoint.Path(), zeroLimits),
                  alaitake::ErrorCode::InvalidArgument);

    std::vector<std::uint8_t> corrupted = bytes;
    corrupted[100] = static_cast<std::uint8_t>(corrupted[100] ^ 0x55U);
    TemporaryFile corruptedCheckpoint(".ckpt");
    corruptedCheckpoint.Write(corrupted);
    ExpectFailure(alaitake::RuntimeModelLoader::LoadCheckpoint(
                      corruptedCheckpoint.Path()),
                  alaitake::ErrorCode::InvalidArgument);

    std::vector<std::uint8_t> truncated(bytes.begin(), bytes.begin() + 40);
    TemporaryFile truncatedCheckpoint(".ckpt");
    truncatedCheckpoint.Write(truncated);
    ExpectFailure(alaitake::RuntimeModelLoader::LoadCheckpoint(
                      truncatedCheckpoint.Path()),
                  alaitake::ErrorCode::InvalidArgument);

    ExpectFailure(alaitake::RuntimeModelLoader::LoadCheckpoint(""),
                  alaitake::ErrorCode::InvalidArgument);
    ExpectFailure(
        alaitake::RuntimeModelLoader::LoadCheckpoint(
            checkpoint.Path() + ".missing"),
        alaitake::ErrorCode::IoFailure);

    alaitake::Tokenizer tokenizer = CreateByteTokenizer();
    TemporaryFile tokenizerFile(".ala");
    SaveTokenizer(tokenizer, tokenizerFile.Path());
    const alaitake::Tokenizer loadedTokenizer = RequireResult(
        alaitake::RuntimeModelLoader::LoadTokenizer(
            tokenizerFile.Path(), config));
    ALAITAKE_EXPECT_EQ(loadedTokenizer.GetVocabulary().Size(),
                       config.vocabularySize);
    alaitake::ModelConfig mismatchedConfig = config;
    mismatchedConfig.vocabularySize = 261U;
    ExpectFailure(alaitake::RuntimeModelLoader::LoadTokenizer(
                      tokenizerFile.Path(), mismatchedConfig),
                  alaitake::ErrorCode::InvalidArgument);
    ExpectFailure(
        alaitake::RuntimeModelLoader::LoadTokenizer("", config),
        alaitake::ErrorCode::InvalidArgument);
}

ALAITAKE_TEST_CASE(TokenSamplerFiltersAndIsDeterministic) {
    const alaitake::Tensor logits = MakeTensor<float>(
        {1, 1, 6}, {0.0F, 2.0F, 2.0F, 1.0F, 1.5F, 0.5F});
    const std::vector<alaitake::TokenId> all = {0U, 1U, 2U, 3U, 4U, 5U};
    const std::vector<alaitake::TokenId> some = {3U, 4U};

    alaitake::SamplingRandom greedyRandom(9U);
    alaitake::SamplingParameters greedy;
    greedy.temperature = 0.0;
    // Tokens 1 and 2 tie for the maximum; the lower ID wins.
    const alaitake::TokenId greedyToken = RequireResult(
        alaitake::SelectNextToken(logits, 0U, 6U, all, greedy, greedyRandom));
    ALAITAKE_EXPECT_EQ(greedyToken, alaitake::TokenId{1});
    const alaitake::TokenId restrictedGreedy = RequireResult(
        alaitake::SelectNextToken(logits, 0U, 6U, some, greedy, greedyRandom));
    ALAITAKE_EXPECT_EQ(restrictedGreedy, alaitake::TokenId{4});

    alaitake::SamplingParameters topK;
    topK.temperature = 1.0;
    topK.topK = 1U;
    alaitake::SamplingRandom topKRandom(5U);
    for (std::size_t iteration = 0U; iteration < 16U; ++iteration) {
        const alaitake::TokenId token = RequireResult(
            alaitake::SelectNextToken(logits, 0U, 6U, all, topK, topKRandom));
        ALAITAKE_EXPECT_EQ(token, alaitake::TokenId{1});
    }

    alaitake::SamplingParameters topP;
    topP.temperature = 1.0;
    topP.topP = 1.0e-6;
    alaitake::SamplingRandom topPRandom(5U);
    for (std::size_t iteration = 0U; iteration < 16U; ++iteration) {
        const alaitake::TokenId token = RequireResult(
            alaitake::SelectNextToken(logits, 0U, 6U, all, topP, topPRandom));
        ALAITAKE_EXPECT_EQ(token, alaitake::TokenId{1});
    }

    alaitake::SamplingParameters sampling;
    sampling.temperature = 1.0;
    std::vector<alaitake::TokenId> firstSequence;
    std::vector<alaitake::TokenId> secondSequence;
    alaitake::SamplingRandom firstRandom(123U);
    alaitake::SamplingRandom secondRandom(123U);
    for (std::size_t iteration = 0U; iteration < 64U; ++iteration) {
        const alaitake::TokenId first = RequireResult(alaitake::SelectNextToken(
            logits, 0U, 6U, all, sampling, firstRandom));
        const alaitake::TokenId second =
            RequireResult(alaitake::SelectNextToken(
                logits, 0U, 6U, all, sampling, secondRandom));
        ALAITAKE_EXPECT_EQ(first, second);
        ALAITAKE_EXPECT_TRUE(first < 6U);
        firstSequence.push_back(first);
        secondSequence.push_back(second);
    }
    ALAITAKE_EXPECT_EQ(firstSequence, secondSequence);

    const double uniform = firstRandom.Uniform01();
    ALAITAKE_EXPECT_TRUE(uniform >= 0.0 && uniform < 1.0);

    alaitake::SamplingParameters invalidTemperature = sampling;
    invalidTemperature.temperature = -1.0;
    ExpectFailure(alaitake::SelectNextToken(
                      logits, 0U, 6U, all, invalidTemperature, firstRandom),
                  alaitake::ErrorCode::InvalidArgument);
    alaitake::SamplingParameters invalidTopP = sampling;
    invalidTopP.topP = 0.0;
    ExpectFailure(alaitake::SelectNextToken(
                      logits, 0U, 6U, all, invalidTopP, firstRandom),
                  alaitake::ErrorCode::InvalidArgument);
    const std::vector<alaitake::TokenId> outOfRange = {99U};
    ExpectFailure(alaitake::SelectNextToken(
                      logits, 0U, 6U, outOfRange, sampling, firstRandom),
                  alaitake::ErrorCode::OutOfRange);
    ExpectFailure(alaitake::SelectNextToken(
                      logits, 0U, 6U, {}, sampling, firstRandom),
                  alaitake::ErrorCode::InvalidArgument);
    ExpectFailure(alaitake::SelectNextToken(
                      logits, 1U, 6U, all, sampling, firstRandom),
                  alaitake::ErrorCode::InvalidArgument);
    const alaitake::Tensor nonFinite = MakeTensor<float>(
        {1, 1, 2}, {0.0F, std::numeric_limits<float>::quiet_NaN()});
    const std::vector<alaitake::TokenId> two = {0U, 1U};
    ExpectFailure(alaitake::SelectNextToken(
                      nonFinite, 0U, 2U, two, sampling, firstRandom),
                  alaitake::ErrorCode::InternalError);
}

ALAITAKE_TEST_CASE(InferenceEngineGeneratesAndStops) {
    const alaitake::ModelConfig config = TinyConfig();
    const alaitake::AlaitakeModel model =
        RequireResult(alaitake::ModelFactory::Create(config, 29U));
    const std::vector<std::uint8_t> bytes =
        BuildCheckpointBytes(model, 3U);
    TemporaryFile checkpointFile(".ckpt");
    checkpointFile.Write(bytes);
    alaitake::Tokenizer tokenizer = CreateByteTokenizer();
    TemporaryFile tokenizerFile(".ala");
    SaveTokenizer(tokenizer, tokenizerFile.Path());

    alaitake::InferenceEngine engine = RequireResult(
        alaitake::InferenceEngine::Load(checkpointFile.Path(),
                                        tokenizerFile.Path()));
    ALAITAKE_EXPECT_EQ(engine.ModelInfo().globalStep, std::uint64_t{3});
    ALAITAKE_EXPECT_TRUE(engine.MemoryPlan().TotalBytes() > 0U);
    ALAITAKE_EXPECT_EQ(engine.GetTokenizer().GetVocabulary().Size(),
                       std::size_t{260});

    const std::vector<alaitake::TokenId> encoded =
        RequireResult(engine.Encode("abc"));
    ALAITAKE_EXPECT_EQ(encoded.size(), std::size_t{3});
    ALAITAKE_EXPECT_EQ(RequireResult(engine.Decode(encoded)),
                       std::string("abc"));
    ExpectFailure(engine.Encode(""), alaitake::ErrorCode::InvalidArgument);
    ExpectFailure(engine.Forward({}), alaitake::ErrorCode::InvalidArgument);
    ExpectFailure(engine.Forward({0, 1, 2, 3, 4, 5}),
                  alaitake::ErrorCode::InvalidArgument);
    ExpectFailure(engine.Forward({260U}), alaitake::ErrorCode::OutOfRange);

    const alaitake::TokenId tokenA = 65U;
    const alaitake::TokenId tokenB = 66U;
    const alaitake::TokenId tokenC = 67U;
    const std::vector<alaitake::TokenId> prompt = {tokenA, tokenB, tokenC};

    alaitake::GenerationOptions options;
    options.maxNewTokens = 2U;
    options.temperature = 0.0;
    options.stopOnEndOfSequence = false;
    const alaitake::GenerationResult greedy =
        RequireResult(engine.GenerateTokens(prompt, options));
    ALAITAKE_EXPECT_EQ(greedy.stopReason,
                       alaitake::StopReason::MaximumLength);
    ALAITAKE_EXPECT_EQ(greedy.generatedTokenIds.size(), std::size_t{2});
    ALAITAKE_EXPECT_EQ(greedy.finalContextTokens, std::size_t{5});
    ALAITAKE_EXPECT_EQ(greedy.modelForwardCalls, std::size_t{2});

    // Compare against repeated full-sequence forward argmax.
    std::vector<alaitake::TokenId> context = prompt;
    std::vector<alaitake::TokenId> expectedTokens;
    for (std::size_t step = 0U; step < 2U; ++step) {
        const alaitake::Logits logits = RequireResult(engine.Forward(context));
        const std::size_t rowOffset =
            (logits.SequenceLength() - 1U) * logits.VocabularySize();
        const alaitake::TokenId next = GreedyRegularToken(
            logits.Values(), rowOffset, logits.VocabularySize());
        expectedTokens.push_back(next);
        context.push_back(next);
    }
    ALAITAKE_EXPECT_EQ(greedy.generatedTokenIds, expectedTokens);

    const alaitake::GenerationResult greedyAgain =
        RequireResult(engine.GenerateTokens(prompt, options));
    ALAITAKE_EXPECT_EQ(greedyAgain.generatedTokenIds, greedy.generatedTokenIds);

    std::vector<alaitake::TokenId> streamed;
    std::string streamedText;
    options.maxNewTokens = 3U;
    const alaitake::GenerationResult streamedResult =
        RequireResult(engine.GenerateTokens(
            prompt, options,
            [&streamed, &streamedText](alaitake::TokenId token,
                                       std::string_view piece) {
                streamed.push_back(token);
                streamedText.append(piece);
                return alaitake::Status::Ok();
            }));
    ALAITAKE_EXPECT_EQ(streamed, streamedResult.generatedTokenIds);
    ALAITAKE_EXPECT_EQ(streamedText, streamedResult.generatedText);

    ExpectFailure(engine.GenerateTokens(
                      prompt, options,
                      [](alaitake::TokenId, std::string_view) {
                          return alaitake::Status::Failure(
                              alaitake::ErrorCode::InternalError,
                              "cancelled");
                      }),
                  alaitake::ErrorCode::InternalError);

    options.maxNewTokens = 4U;
    const alaitake::GenerationResult stoppedOnFirst =
        RequireResult(engine.GenerateTokens(
            prompt, [&]() {
                alaitake::GenerationOptions stopped = options;
                stopped.stopTokenIds = {expectedTokens[0]};
                stopped.maxNewTokens = 4U;
                return stopped;
            }()));
    ALAITAKE_EXPECT_EQ(stoppedOnFirst.stopReason,
                       alaitake::StopReason::StopToken);
    ALAITAKE_EXPECT_TRUE(stoppedOnFirst.generatedTokenIds.empty());
    ALAITAKE_EXPECT_TRUE(stoppedOnFirst.stopToken.has_value());
    if (stoppedOnFirst.stopToken.has_value()) {
        ALAITAKE_EXPECT_EQ(stoppedOnFirst.stopToken.value(),
                           expectedTokens[0]);
    }

    // Prompt fills the context window; no token can be generated.
    options.stopTokenIds.clear();
    options.maxNewTokens = 2U;
    const std::vector<alaitake::TokenId> fullPrompt = {65U, 66U, 67U, 68U,
                                                       69U};
    const alaitake::GenerationResult contextFull =
        RequireResult(engine.GenerateTokens(fullPrompt, options));
    ALAITAKE_EXPECT_EQ(contextFull.stopReason,
                       alaitake::StopReason::ContextLimit);
    ALAITAKE_EXPECT_TRUE(contextFull.generatedTokenIds.empty());

    // One free context slot yields one token and then stops at the limit.
    options.maxNewTokens = 3U;
    const alaitake::GenerationResult contextOne =
        RequireResult(engine.GenerateTokens(
            std::vector<alaitake::TokenId>{65U, 66U, 67U, 68U}, options));
    ALAITAKE_EXPECT_EQ(contextOne.stopReason,
                       alaitake::StopReason::ContextLimit);
    ALAITAKE_EXPECT_EQ(contextOne.generatedTokenIds.size(), std::size_t{1});

    // Overlong prompts are truncated or rejected according to policy.
    const std::vector<alaitake::TokenId> longPrompt = {
        65U, 66U, 67U, 68U, 69U, 70U, 71U};
    options.maxNewTokens = 2U;
    options.contextOverflow =
        alaitake::ContextOverflowPolicy::TruncateOldest;
    const alaitake::GenerationResult truncated =
        RequireResult(engine.GenerateTokens(longPrompt, options));
    ALAITAKE_EXPECT_EQ(truncated.promptTokenIds.size(), std::size_t{3});
    ALAITAKE_EXPECT_EQ(truncated.promptTokenIds,
                       (std::vector<alaitake::TokenId>{69U, 70U, 71U}));
    ALAITAKE_EXPECT_EQ(truncated.generatedTokenIds.size(), std::size_t{2});
    ALAITAKE_EXPECT_EQ(truncated.stopReason,
                       alaitake::StopReason::MaximumLength);
    options.contextOverflow = alaitake::ContextOverflowPolicy::Reject;
    ExpectFailure(engine.GenerateTokens(longPrompt, options),
                  alaitake::ErrorCode::InvalidArgument);

    // Token and option validation.
    ExpectFailure(engine.GenerateTokens({}, options),
                  alaitake::ErrorCode::InvalidArgument);
    ExpectFailure(engine.GenerateTokens({260U}, options),
                  alaitake::ErrorCode::OutOfRange);
    alaitake::GenerationOptions invalidOptions = options;
    invalidOptions.contextOverflow =
        alaitake::ContextOverflowPolicy::TruncateOldest;
    invalidOptions.maxNewTokens = 0U;
    ExpectFailure(engine.GenerateTokens(prompt, invalidOptions),
                  alaitake::ErrorCode::InvalidArgument);
    invalidOptions = options;
    invalidOptions.contextOverflow =
        alaitake::ContextOverflowPolicy::TruncateOldest;
    invalidOptions.temperature = -0.5;
    ExpectFailure(engine.GenerateTokens(prompt, invalidOptions),
                  alaitake::ErrorCode::InvalidArgument);
    invalidOptions = options;
    invalidOptions.contextOverflow =
        alaitake::ContextOverflowPolicy::TruncateOldest;
    invalidOptions.topP = 1.5;
    ExpectFailure(engine.GenerateTokens(prompt, invalidOptions),
                  alaitake::ErrorCode::InvalidArgument);
    invalidOptions = options;
    invalidOptions.contextOverflow =
        alaitake::ContextOverflowPolicy::TruncateOldest;
    invalidOptions.stopTokenIds = {260U};
    ExpectFailure(engine.GenerateTokens(prompt, invalidOptions),
                  alaitake::ErrorCode::OutOfRange);
    invalidOptions = options;
    invalidOptions.maxNewTokens =
        engine.Limits().maximumNewTokens + 1U;
    ExpectFailure(engine.GenerateTokens(prompt, invalidOptions),
                  alaitake::ErrorCode::InvalidArgument);
    ExpectFailure(engine.Generate("", options),
                  alaitake::ErrorCode::InvalidArgument);

    alaitake::GenerationOptions sampling;
    sampling.maxNewTokens = 2U;
    sampling.temperature = 0.8;
    sampling.topK = 10U;
    sampling.topP = 0.9;
    sampling.seed = 77U;
    sampling.stopOnEndOfSequence = false;
    sampling.contextOverflow = alaitake::ContextOverflowPolicy::TruncateOldest;
    const alaitake::GenerationResult sampleFirst =
        RequireResult(engine.GenerateTokens(prompt, sampling));
    const alaitake::GenerationResult sampleSecond =
        RequireResult(engine.GenerateTokens(prompt, sampling));
    ALAITAKE_EXPECT_EQ(sampleFirst.generatedTokenIds,
                       sampleSecond.generatedTokenIds);
    ALAITAKE_EXPECT_EQ(sampleFirst.generatedTokenIds.size(), std::size_t{2});
    ALAITAKE_EXPECT_EQ(sampleFirst.stopReason,
                       alaitake::StopReason::MaximumLength);
}

ALAITAKE_TEST_CASE(InferenceEngineStopsAtEndOfSequence) {
    alaitake::ModelConfig config = TinyConfig();
    config.dataType = alaitake::DataType::Float32;
    alaitake::AlaitakeModel model =
        RequireResult(alaitake::ModelFactory::Create(config, 31U));
    std::vector<alaitake::Tensor*> parameters =
        model.MutableParameterTensors();
    ALAITAKE_EXPECT_FALSE(parameters.empty());
    alaitake::Tensor& outputBias = *parameters.back();
    ALAITAKE_EXPECT_TRUE(outputBias.IsTyped<float>());
    float* biasData = outputBias.Data<float>();
    biasData[2] = 1000.0F;

    const std::vector<std::uint8_t> bytes =
        BuildCheckpointBytes(model, 1U);
    TemporaryFile checkpointFile(".ckpt");
    checkpointFile.Write(bytes);
    alaitake::Tokenizer tokenizer = CreateByteTokenizer();
    TemporaryFile tokenizerFile(".ala");
    SaveTokenizer(tokenizer, tokenizerFile.Path());
    alaitake::InferenceEngine engine = RequireResult(
        alaitake::InferenceEngine::Load(checkpointFile.Path(),
                                        tokenizerFile.Path()));

    alaitake::GenerationOptions options;
    options.maxNewTokens = 2U;
    options.temperature = 0.0;
    const alaitake::GenerationResult result =
        RequireResult(engine.Generate("A", options));
    ALAITAKE_EXPECT_EQ(result.stopReason,
                       alaitake::StopReason::EndOfSequence);
    ALAITAKE_EXPECT_TRUE(result.generatedTokenIds.empty());
    ALAITAKE_EXPECT_TRUE(result.stopToken.has_value());
    if (result.stopToken.has_value()) {
        ALAITAKE_EXPECT_EQ(result.stopToken.value(), alaitake::TokenId{2});
    }
}

ALAITAKE_TEST_CASE(Int8QuantizationQuantizesAndReconstructs) {
    const alaitake::Tensor matrix = MakeTensor<float>(
        {2, 4}, {1.0F, 0.0F, -1.0F, 0.5F, 0.0F, 0.0F, 0.0F, 0.0F});
    const alaitake::QuantizedMatrix quantized =
        RequireResult(alaitake::QuantizeMatrixInt8PerRow(matrix));
    ALAITAKE_EXPECT_EQ(quantized.rows, std::size_t{2});
    ALAITAKE_EXPECT_EQ(quantized.columns, std::size_t{4});
    ALAITAKE_EXPECT_EQ(quantized.originalType, alaitake::DataType::Float32);
    ALAITAKE_EXPECT_EQ(quantized.values.size(), std::size_t{8});
    ALAITAKE_EXPECT_EQ(quantized.scales.size(), std::size_t{2});
    ALAITAKE_EXPECT_NEAR(quantized.scales[0], 1.0 / 127.0, 1.0e-12);
    ALAITAKE_EXPECT_EQ(quantized.scales[1], 0.0);
    ALAITAKE_EXPECT_EQ(quantized.values[0], std::int8_t{127});
    ALAITAKE_EXPECT_EQ(quantized.values[2], std::int8_t{-127});
    for (std::size_t index = 4U; index < 8U; ++index) {
        ALAITAKE_EXPECT_EQ(quantized.values[index], std::int8_t{0});
    }
    ALAITAKE_EXPECT_EQ(quantized.StorageBytes(),
                       std::size_t{8U + 2U * sizeof(double)});

    const alaitake::Tensor reconstructed =
        RequireResult(alaitake::DequantizeMatrixInt8(quantized));
    ALAITAKE_EXPECT_EQ(reconstructed.Type(), alaitake::DataType::Float32);
    ALAITAKE_EXPECT_EQ(reconstructed.NumElements(), std::size_t{8});
    ALAITAKE_EXPECT_TRUE(reconstructed.Shape() == matrix.Shape());
    const float* originalData = matrix.Data<float>();
    const float* reconstructedData = reconstructed.Data<float>();
    for (std::size_t index = 4U; index < 8U; ++index) {
        ALAITAKE_EXPECT_EQ(reconstructedData[index], 0.0F);
    }
    for (std::size_t index = 0U; index < 4U; ++index) {
        ALAITAKE_EXPECT_NEAR(
            static_cast<double>(reconstructedData[index]),
            static_cast<double>(originalData[index]),
            quantized.scales[0] * 0.5 + 1.0e-6);
    }

    const alaitake::QuantizationErrorStats stats =
        RequireResult(alaitake::EvaluateQuantizationError(matrix,
                                                           reconstructed));
    ALAITAKE_EXPECT_EQ(stats.elements, std::size_t{8});
    ALAITAKE_EXPECT_TRUE(stats.maximumAbsoluteError <=
                         quantized.scales[0] * 0.5 + 1.0e-6);
    ALAITAKE_EXPECT_TRUE(stats.meanAbsoluteError > 0.0);
    ALAITAKE_EXPECT_TRUE(stats.meanAbsoluteError <=
                         stats.maximumAbsoluteError);
    ALAITAKE_EXPECT_TRUE(stats.relativeFrobeniusError > 0.0);
    ALAITAKE_EXPECT_TRUE(stats.relativeFrobeniusError < 0.05);

    const alaitake::Tensor zeroMatrix =
        MakeTensor<double>({1, 3}, {0.0, 0.0, 0.0});
    const alaitake::QuantizedMatrix zeroQuantized =
        RequireResult(alaitake::QuantizeMatrixInt8PerRow(zeroMatrix));
    ALAITAKE_EXPECT_EQ(zeroQuantized.scales[0], 0.0);
    const alaitake::Tensor zeroReconstructed =
        RequireResult(alaitake::DequantizeMatrixInt8(zeroQuantized));
    const alaitake::QuantizationErrorStats zeroStats =
        RequireResult(alaitake::EvaluateQuantizationError(
            zeroMatrix, zeroReconstructed));
    ALAITAKE_EXPECT_EQ(zeroStats.maximumAbsoluteError, 0.0);
    ALAITAKE_EXPECT_EQ(zeroStats.meanAbsoluteError, 0.0);
    ALAITAKE_EXPECT_EQ(zeroStats.relativeFrobeniusError, 0.0);

    ExpectFailure(alaitake::QuantizeMatrixInt8PerRow(
                      MakeTensor<float>({4}, {1.0F, 2.0F, 3.0F, 4.0F})),
                  alaitake::ErrorCode::InvalidArgument);
    ExpectFailure(alaitake::QuantizeMatrixInt8PerRow(
                      MakeTensor<std::int32_t>({2, 2}, {1, 2, 3, 4})),
                  alaitake::ErrorCode::NotSupported);
    ExpectFailure(
        alaitake::QuantizeMatrixInt8PerRow(MakeTensor<float>(
            {2, 1}, {0.0F, std::numeric_limits<float>::quiet_NaN()})),
        alaitake::ErrorCode::InvalidArgument);

    alaitake::QuantizedMatrix invalid = quantized;
    invalid.values.pop_back();
    ExpectFailure(alaitake::DequantizeMatrixInt8(invalid),
                  alaitake::ErrorCode::InvalidArgument);
    invalid = quantized;
    invalid.scales[0] = -1.0;
    ExpectFailure(alaitake::DequantizeMatrixInt8(invalid),
                  alaitake::ErrorCode::InvalidArgument);
    invalid = quantized;
    invalid.scales.pop_back();
    ExpectFailure(alaitake::DequantizeMatrixInt8(invalid),
                  alaitake::ErrorCode::InvalidArgument);
    invalid = quantized;
    invalid.originalType = alaitake::DataType::Int32;
    ExpectFailure(alaitake::DequantizeMatrixInt8(invalid),
                  alaitake::ErrorCode::NotSupported);
    invalid = quantized;
    invalid.rows = 0U;
    ExpectFailure(alaitake::DequantizeMatrixInt8(invalid),
                  alaitake::ErrorCode::InvalidArgument);

    ExpectFailure(alaitake::EvaluateQuantizationError(
                      matrix,
                      MakeTensor<double>({2, 4}, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                                   0.0, 0.0})),
                  alaitake::ErrorCode::InvalidArgument);
    ExpectFailure(alaitake::EvaluateQuantizationError(
                      matrix,
                      MakeTensor<float>({4, 2}, {0.0F, 0.0F, 0.0F, 0.0F, 0.0F,
                                                 0.0F, 0.0F, 0.0F})),
                  alaitake::ErrorCode::InvalidArgument);
}

ALAITAKE_TEST_CASE(RuntimeMemoryPlanningAndProcessMemory) {
    const alaitake::ModelConfig config = TinyConfig();
    const alaitake::AlaitakeModel model =
        RequireResult(alaitake::ModelFactory::Create(config, 37U));
    std::size_t parameterBytes = 0U;
    for (const alaitake::Tensor* parameter : model.ParameterTensors()) {
        parameterBytes += parameter->NumElements() *
                          alaitake::DataTypeSize(parameter->Type());
    }
    const alaitake::RuntimeMemoryPlan plan =
        RequireResult(alaitake::PlanInferenceMemory(config, {}));
    ALAITAKE_EXPECT_EQ(plan.parameterBytes, parameterBytes);
    ALAITAKE_EXPECT_EQ(plan.keyValueCacheBytes,
                       std::size_t{1U * 2U * 5U * 8U * sizeof(float)});
    ALAITAKE_EXPECT_TRUE(plan.workspaceBytesEstimate > 0U);
    ALAITAKE_EXPECT_EQ(plan.TotalBytes(),
                       plan.parameterBytes + plan.keyValueCacheBytes +
                           plan.workspaceBytesEstimate);

    alaitake::RuntimeLimits limits;
    limits.maximumMemoryBytes = plan.TotalBytes();
    ALAITAKE_EXPECT_TRUE(
        alaitake::PlanInferenceMemory(config, limits).IsOk());
    limits.maximumMemoryBytes = plan.TotalBytes() - 1U;
    ExpectFailure(alaitake::PlanInferenceMemory(config, limits),
                  alaitake::ErrorCode::OutOfMemory);

    alaitake::RuntimeLimits badLimits;
    badLimits.maximumCheckpointBytes = 0U;
    ExpectFailure(alaitake::PlanInferenceMemory(config, badLimits),
                  alaitake::ErrorCode::InvalidArgument);
    badLimits = {};
    badLimits.maximumMemoryBytes = 0U;
    ExpectFailure(alaitake::PlanInferenceMemory(config, badLimits),
                  alaitake::ErrorCode::InvalidArgument);
    badLimits = {};
    badLimits.maximumNewTokens = 0U;
    ExpectFailure(alaitake::PlanInferenceMemory(config, badLimits),
                  alaitake::ErrorCode::InvalidArgument);

    alaitake::ModelConfig invalidConfig = config;
    invalidConfig.embeddingDimension = 0U;
    ExpectFailure(alaitake::PlanInferenceMemory(invalidConfig, {}),
                  alaitake::ErrorCode::InvalidArgument);

    const alaitake::ProcessMemoryUsage memory =
        alaitake::QueryProcessMemoryUsage();
    if (memory.available) {
        ALAITAKE_EXPECT_TRUE(memory.residentBytes > 0U);
        ALAITAKE_EXPECT_TRUE(memory.peakResidentBytes >= memory.residentBytes);
    }
}
