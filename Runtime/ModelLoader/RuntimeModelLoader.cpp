#include "Runtime/ModelLoader/RuntimeModelLoader.h"

#include "Core/Numerical/DataType.h"
#include "Core/Numerical/TensorShape.h"
#include "Model/ModelFactory.h"
#include "Model/Parameters/ParameterLayout.h"
#include "Runtime/Memory/RuntimeMemory.h"
#include "Runtime/Quantization/QuantizedModelFile.h"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

constexpr std::string_view kCheckpointMagic = "ALAITAKE-CHECKPOINT";
constexpr std::uint32_t kCheckpointVersion = 1U;
constexpr std::size_t kMaximumTensorRank = 8U;
constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr std::size_t kChecksumBytes = 8U;

class ByteReader {
public:
    ByteReader(const std::uint8_t* data, std::size_t size)
        : mData(data), mSize(size) {}

    Status ReadU8(std::uint8_t& value) {
        if (Remaining() < 1U) {
            return Truncated();
        }
        value = mData[mOffset];
        ++mOffset;
        return Status::Ok();
    }

    Status ReadU32(std::uint32_t& value) {
        if (Remaining() < 4U) {
            return Truncated();
        }
        value = 0U;
        for (std::size_t index = 0; index < 4U; ++index) {
            value |= static_cast<std::uint32_t>(mData[mOffset + index])
                     << static_cast<std::uint32_t>(index * 8U);
        }
        mOffset += 4U;
        return Status::Ok();
    }

    Status ReadU64(std::uint64_t& value) {
        if (Remaining() < 8U) {
            return Truncated();
        }
        value = 0U;
        for (std::size_t index = 0; index < 8U; ++index) {
            value |= static_cast<std::uint64_t>(mData[mOffset + index])
                     << static_cast<std::uint64_t>(index * 8U);
        }
        mOffset += 8U;
        return Status::Ok();
    }

    Status ReadF64(double& value) {
        std::uint64_t bits = 0U;
        const Status status = ReadU64(bits);
        if (!status) {
            return status;
        }
        value = std::bit_cast<double>(bits);
        return Status::Ok();
    }

    Status ReadMagic(std::size_t count, std::string& destination) {
        if (Remaining() < count) {
            return Truncated();
        }
        destination.assign(reinterpret_cast<const char*>(mData + mOffset),
                           count);
        mOffset += count;
        return Status::Ok();
    }

    std::size_t Remaining() const noexcept {
        return mSize - mOffset;
    }

private:
    static Status Truncated() {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Checkpoint payload is truncated");
    }

    const std::uint8_t* mData;
    std::size_t mSize;
    std::size_t mOffset = 0U;
};

std::uint64_t ComputeFnv1a(const std::uint8_t* data,
                           std::size_t count) noexcept {
    std::uint64_t hash = kFnvOffsetBasis;
    for (std::size_t index = 0; index < count; ++index) {
        hash ^= static_cast<std::uint64_t>(data[index]);
        hash *= kFnvPrime;
    }
    return hash;
}

Status ValidateModelConfigForFormat(const ModelConfig& config) {
    const Status validation = config.Validate();
    if (!validation) {
        return validation;
    }
    constexpr std::size_t kDimensionLimit =
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    if (config.vocabularySize > kDimensionLimit ||
        config.embeddingDimension > kDimensionLimit ||
        config.transformerLayers > kDimensionLimit ||
        config.attentionHeadCount > kDimensionLimit ||
        config.feedForwardDimension > kDimensionLimit ||
        config.contextLength > kDimensionLimit) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Model configuration dimensions exceed the checkpoint format range");
    }
    return Status::Ok();
}

Result<ModelConfig> ReadModelConfig(ByteReader& reader) {
    constexpr std::size_t kDimensionCount = 6U;
    std::uint64_t values[kDimensionCount] = {};
    for (std::size_t index = 0; index < kDimensionCount; ++index) {
        const Status status = reader.ReadU64(values[index]);
        if (!status) {
            return Result<ModelConfig>::Failure(status);
        }
        if (values[index] >
            static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            return Result<ModelConfig>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Checkpoint model dimension exceeds addressable range"));
        }
    }

    ModelConfig config;
    config.vocabularySize = static_cast<std::size_t>(values[0]);
    config.embeddingDimension = static_cast<std::size_t>(values[1]);
    config.transformerLayers = static_cast<std::size_t>(values[2]);
    config.attentionHeadCount = static_cast<std::size_t>(values[3]);
    config.feedForwardDimension = static_cast<std::size_t>(values[4]);
    config.contextLength = static_cast<std::size_t>(values[5]);

    Status status = reader.ReadF64(config.layerNormEpsilon);
    if (!status) {
        return Result<ModelConfig>::Failure(status);
    }
    status = reader.ReadF64(config.initializationStandardDeviation);
    if (!status) {
        return Result<ModelConfig>::Failure(status);
    }
    std::uint32_t dataTypeValue = 0U;
    std::uint32_t positionalValue = 0U;
    std::uint32_t activationValue = 0U;
    status = reader.ReadU32(dataTypeValue);
    if (!status) {
        return Result<ModelConfig>::Failure(status);
    }
    status = reader.ReadU32(positionalValue);
    if (!status) {
        return Result<ModelConfig>::Failure(status);
    }
    status = reader.ReadU32(activationValue);
    if (!status) {
        return Result<ModelConfig>::Failure(status);
    }
    if (dataTypeValue != static_cast<std::uint32_t>(DataType::Float32) &&
        dataTypeValue != static_cast<std::uint32_t>(DataType::Float64)) {
        return Result<ModelConfig>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint model data type is not supported"));
    }
    if (positionalValue !=
        static_cast<std::uint32_t>(
            PositionalEncodingType::LearnedAbsolute)) {
        return Result<ModelConfig>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint positional encoding type is not supported"));
    }
    if (activationValue != static_cast<std::uint32_t>(ActivationType::Relu) &&
        activationValue != static_cast<std::uint32_t>(ActivationType::Gelu)) {
        return Result<ModelConfig>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint feed-forward activation type is not supported"));
    }
    config.dataType = static_cast<DataType>(dataTypeValue);
    config.positionalEncoding =
        static_cast<PositionalEncodingType>(positionalValue);
    config.feedForwardActivation =
        static_cast<ActivationType>(activationValue);

    const Status validation = ValidateModelConfigForFormat(config);
    if (!validation) {
        return Result<ModelConfig>::Failure(validation);
    }
    return Result<ModelConfig>::Success(config);
}

Result<Tensor> ReadTensor(ByteReader& reader) {
    std::uint8_t typeValue = 0U;
    std::uint8_t rankValue = 0U;
    Status status = reader.ReadU8(typeValue);
    if (!status) {
        return Result<Tensor>::Failure(status);
    }
    status = reader.ReadU8(rankValue);
    if (!status) {
        return Result<Tensor>::Failure(status);
    }
    const DataType dataType = static_cast<DataType>(typeValue);
    if (dataType != DataType::Float32 && dataType != DataType::Float64) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint tensor data type is not supported"));
    }
    if (rankValue == 0U || rankValue > kMaximumTensorRank) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint tensor rank is outside the supported range"));
    }
    std::vector<std::size_t> dimensions;
    try {
        dimensions.reserve(rankValue);
    } catch (const std::bad_alloc&) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Checkpoint tensor dimensions allocation failed"));
    }
    for (std::size_t axis = 0; axis < rankValue; ++axis) {
        std::uint64_t dimension = 0U;
        status = reader.ReadU64(dimension);
        if (!status) {
            return Result<Tensor>::Failure(status);
        }
        if (dimension == 0U ||
            dimension > static_cast<std::uint64_t>(
                            std::numeric_limits<std::uint32_t>::max())) {
            return Result<Tensor>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Checkpoint tensor dimension is outside the supported range"));
        }
        dimensions.push_back(static_cast<std::size_t>(dimension));
    }
    Result<TensorShape> shapeResult = TensorShape::Create(dimensions);
    if (!shapeResult) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint tensor shape is invalid: " +
                shapeResult.Error().Message()));
    }
    const std::size_t elementCount = shapeResult.Value().NumElements();
    const std::size_t bytesPerElement = DataTypeSize(dataType);
    if (bytesPerElement == 0U ||
        elementCount > reader.Remaining() / bytesPerElement) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint tensor payload is truncated"));
    }
    Result<Tensor> tensorResult =
        Tensor::Zeros(dataType, shapeResult.Value());
    if (!tensorResult) {
        return Result<Tensor>::Failure(tensorResult.Error());
    }
    Tensor tensor = std::move(tensorResult).Value();
    if (dataType == DataType::Float32) {
        float* data = tensor.Data<float>();
        for (std::size_t index = 0; index < elementCount; ++index) {
            std::uint32_t bits = 0U;
            status = reader.ReadU32(bits);
            if (!status) {
                return Result<Tensor>::Failure(status);
            }
            data[index] = std::bit_cast<float>(bits);
        }
    } else {
        double* data = tensor.Data<double>();
        for (std::size_t index = 0; index < elementCount; ++index) {
            std::uint64_t bits = 0U;
            status = reader.ReadU64(bits);
            if (!status) {
                return Result<Tensor>::Failure(status);
            }
            data[index] = std::bit_cast<double>(bits);
        }
    }
    return Result<Tensor>::Success(std::move(tensor));
}

bool AllFloatingElementsFinite(const Tensor& tensor) noexcept {
    if (tensor.IsTyped<float>()) {
        const float* data = tensor.Data<float>();
        for (std::size_t index = 0; index < tensor.NumElements(); ++index) {
            if (!std::isfinite(data[index])) {
                return false;
            }
        }
        return true;
    }
    const double* data = tensor.Data<double>();
    for (std::size_t index = 0; index < tensor.NumElements(); ++index) {
        if (!std::isfinite(data[index])) {
            return false;
        }
    }
    return true;
}

bool AllFloatingElementsNonNegative(const Tensor& tensor) noexcept {
    if (tensor.IsTyped<float>()) {
        const float* data = tensor.Data<float>();
        for (std::size_t index = 0; index < tensor.NumElements(); ++index) {
            if (data[index] < 0.0F) {
                return false;
            }
        }
        return true;
    }
    const double* data = tensor.Data<double>();
    for (std::size_t index = 0; index < tensor.NumElements(); ++index) {
        if (data[index] < 0.0) {
            return false;
        }
    }
    return true;
}

Status TensorMatchesLayout(const Tensor& tensor,
                           DataType dataType,
                           const std::vector<std::size_t>& dimensions) {
    if (tensor.Type() != dataType) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint tensor type does not match the expected model layout");
    }
    Result<TensorShape> shapeResult = TensorShape::Create(dimensions);
    if (!shapeResult) {
        return shapeResult.Error();
    }
    if (!(tensor.Shape() == shapeResult.Value())) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint tensor shape does not match the expected model layout");
    }
    return Status::Ok();
}

Status ValidateAdamWConfigValues(double learningRate,
                                 double beta1,
                                 double beta2,
                                 double epsilon,
                                 double weightDecay) {
    if (!std::isfinite(learningRate) || !(learningRate > 0.0)) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint optimizer learning rate must be finite and positive");
    }
    if (!std::isfinite(beta1) || beta1 < 0.0 || beta1 >= 1.0 ||
        !std::isfinite(beta2) || beta2 < 0.0 || beta2 >= 1.0) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint optimizer beta values must be in [0, 1)");
    }
    if (!std::isfinite(epsilon) || !(epsilon > 0.0)) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint optimizer epsilon must be finite and positive");
    }
    if (!std::isfinite(weightDecay) || weightDecay < 0.0) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint optimizer weight decay must be finite and non-negative");
    }
    return Status::Ok();
}

Result<LoadedModel> LoadCheckpointUnchecked(const std::string& checkpointPath,
                                            const RuntimeLimits& limits) {
    if (checkpointPath.empty()) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint path must not be empty"));
    }
    const Status limitsStatus = ValidateRuntimeLimits(limits);
    if (!limitsStatus) {
        return Result<LoadedModel>::Failure(limitsStatus);
    }

    std::ifstream file(checkpointPath, std::ios::binary | std::ios::ate);
    if (!file) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::IoFailure,
            "Unable to open checkpoint file: " + checkpointPath));
    }
    const std::streampos endPosition = file.tellg();
    if (endPosition < std::streampos(0)) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::IoFailure,
            "Unable to determine checkpoint file size: " + checkpointPath));
    }
    const std::size_t fileSize = static_cast<std::size_t>(endPosition);
    if (fileSize > limits.maximumCheckpointBytes) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Checkpoint file exceeds the configured size limit"));
    }
    if (fileSize < kCheckpointMagic.size() + 4U + kChecksumBytes) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint file is too small to be valid"));
    }

    std::vector<std::uint8_t> bytes;
    try {
        bytes.resize(fileSize);
    } catch (const std::bad_alloc&) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Checkpoint buffer allocation failed"));
    } catch (const std::length_error&) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Checkpoint buffer exceeds maximum size"));
    }
    file.seekg(0, std::ios::beg);
    file.read(reinterpret_cast<char*>(bytes.data()),
              static_cast<std::streamsize>(fileSize));
    if (!file) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::IoFailure,
            "Unable to read checkpoint file: " + checkpointPath));
    }

    const std::size_t payloadSize = fileSize - kChecksumBytes;
    std::uint64_t storedChecksum = 0U;
    for (std::size_t index = 0; index < kChecksumBytes; ++index) {
        storedChecksum |=
            static_cast<std::uint64_t>(bytes[payloadSize + index])
            << static_cast<std::uint64_t>(index * 8U);
    }
    if (storedChecksum != ComputeFnv1a(bytes.data(), payloadSize)) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint checksum does not match its contents"));
    }

    ByteReader reader(bytes.data(), payloadSize);
    std::string magic;
    Status status =
        reader.ReadMagic(kCheckpointMagic.size(), magic);
    if (!status) {
        return Result<LoadedModel>::Failure(status);
    }
    if (magic != kCheckpointMagic) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint magic header does not match"));
    }
    std::uint32_t version = 0U;
    status = reader.ReadU32(version);
    if (!status) {
        return Result<LoadedModel>::Failure(status);
    }
    if (version != kCheckpointVersion) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint version is not supported"));
    }

    Result<ModelConfig> configResult = ReadModelConfig(reader);
    if (!configResult) {
        return Result<LoadedModel>::Failure(configResult.Error());
    }
    const ModelConfig config = configResult.Value();

    Result<RuntimeMemoryPlan> planResult =
        PlanInferenceMemory(config, limits);
    if (!planResult) {
        return Result<LoadedModel>::Failure(planResult.Error());
    }

    const std::vector<std::vector<std::size_t>> expectedShapes =
        ExpectedParameterShapes(config);
    std::uint64_t parameterCount = 0U;
    status = reader.ReadU64(parameterCount);
    if (!status) {
        return Result<LoadedModel>::Failure(status);
    }
    if (parameterCount !=
        static_cast<std::uint64_t>(expectedShapes.size())) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint parameter count does not match the model configuration"));
    }

    std::vector<Tensor> parameters;
    try {
        parameters.reserve(static_cast<std::size_t>(parameterCount));
    } catch (const std::bad_alloc&) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Checkpoint parameter list allocation failed"));
    }
    for (std::size_t index = 0;
         index < static_cast<std::size_t>(parameterCount); ++index) {
        Result<Tensor> tensor = ReadTensor(reader);
        if (!tensor) {
            return Result<LoadedModel>::Failure(tensor.Error());
        }
        const Status layoutStatus = TensorMatchesLayout(
            tensor.Value(), config.dataType, expectedShapes[index]);
        if (!layoutStatus) {
            return Result<LoadedModel>::Failure(layoutStatus);
        }
        if (!AllFloatingElementsFinite(tensor.Value())) {
            return Result<LoadedModel>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Checkpoint parameter contains a non-finite value"));
        }
        parameters.push_back(std::move(tensor).Value());
    }

    double learningRate = 0.0;
    double beta1 = 0.0;
    double beta2 = 0.0;
    double epsilon = 0.0;
    double weightDecay = 0.0;
    status = reader.ReadF64(learningRate);
    if (!status) {
        return Result<LoadedModel>::Failure(status);
    }
    status = reader.ReadF64(beta1);
    if (!status) {
        return Result<LoadedModel>::Failure(status);
    }
    status = reader.ReadF64(beta2);
    if (!status) {
        return Result<LoadedModel>::Failure(status);
    }
    status = reader.ReadF64(epsilon);
    if (!status) {
        return Result<LoadedModel>::Failure(status);
    }
    status = reader.ReadF64(weightDecay);
    if (!status) {
        return Result<LoadedModel>::Failure(status);
    }
    const Status optimizerConfigStatus = ValidateAdamWConfigValues(
        learningRate, beta1, beta2, epsilon, weightDecay);
    if (!optimizerConfigStatus) {
        return Result<LoadedModel>::Failure(optimizerConfigStatus);
    }

    std::uint64_t optimizerStepCount = 0U;
    status = reader.ReadU64(optimizerStepCount);
    if (!status) {
        return Result<LoadedModel>::Failure(status);
    }
    std::uint64_t stateCount = 0U;
    status = reader.ReadU64(stateCount);
    if (!status) {
        return Result<LoadedModel>::Failure(status);
    }
    if (stateCount != parameterCount) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint optimizer state count does not match the parameter count"));
    }
    // Optimizer state is validated structurally but not retained by the
    // inference runtime.
    for (std::size_t index = 0;
         index < static_cast<std::size_t>(stateCount); ++index) {
        Result<Tensor> firstMoment = ReadTensor(reader);
        if (!firstMoment) {
            return Result<LoadedModel>::Failure(firstMoment.Error());
        }
        const Status firstLayout = TensorMatchesLayout(
            firstMoment.Value(), config.dataType, expectedShapes[index]);
        if (!firstLayout) {
            return Result<LoadedModel>::Failure(firstLayout);
        }
        if (!AllFloatingElementsFinite(firstMoment.Value())) {
            return Result<LoadedModel>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Checkpoint optimizer moment contains a non-finite value"));
        }
        Result<Tensor> secondMoment = ReadTensor(reader);
        if (!secondMoment) {
            return Result<LoadedModel>::Failure(secondMoment.Error());
        }
        const Status secondLayout = TensorMatchesLayout(
            secondMoment.Value(), config.dataType, expectedShapes[index]);
        if (!secondLayout) {
            return Result<LoadedModel>::Failure(secondLayout);
        }
        if (!AllFloatingElementsFinite(secondMoment.Value()) ||
            !AllFloatingElementsNonNegative(secondMoment.Value())) {
            return Result<LoadedModel>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Checkpoint optimizer moments must be finite and non-negative"));
        }
        std::uint64_t parameterStepCount = 0U;
        status = reader.ReadU64(parameterStepCount);
        if (!status) {
            return Result<LoadedModel>::Failure(status);
        }
        if (parameterStepCount > optimizerStepCount) {
            return Result<LoadedModel>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Checkpoint parameter step count exceeds optimizer step count"));
        }
    }

    std::uint64_t globalStep = 0U;
    status = reader.ReadU64(globalStep);
    if (!status) {
        return Result<LoadedModel>::Failure(status);
    }
    if (reader.Remaining() != 0U) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint contains unexpected trailing bytes"));
    }

    Result<AlaitakeModel> modelResult = ModelFactory::Create(config, 0U);
    if (!modelResult) {
        return Result<LoadedModel>::Failure(modelResult.Error());
    }
    AlaitakeModel model = std::move(modelResult).Value();
    std::vector<Tensor*> modelParameters = model.MutableParameterTensors();
    if (modelParameters.size() != parameters.size()) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Restored model parameter count does not match the checkpoint"));
    }
    for (std::size_t index = 0; index < modelParameters.size(); ++index) {
        if (modelParameters[index] == nullptr) {
            return Result<LoadedModel>::Failure(Status::Failure(
                ErrorCode::InternalError,
                "Model returned a null parameter tensor"));
        }
        const Tensor& source = parameters[index];
        Tensor& destination = *modelParameters[index];
        if (source.Type() != destination.Type() ||
            !(source.Shape() == destination.Shape())) {
            return Result<LoadedModel>::Failure(Status::Failure(
                ErrorCode::InternalError,
                "Restored model parameter layout does not match the checkpoint"));
        }
    }
    for (std::size_t index = 0; index < modelParameters.size(); ++index) {
        *modelParameters[index] = std::move(parameters[index]);
    }

    LoadedModelInfo info;
    info.configuration = config;
    info.parameterCount = model.ParameterCount();
    info.parameterBytes = planResult.Value().parameterBytes;
    info.checkpointBytes = fileSize;
    info.globalStep = globalStep;
    return Result<LoadedModel>::Success(
        LoadedModel{std::move(model), info});
}

}  // namespace

Result<LoadedModel> RuntimeModelLoader::LoadCheckpoint(
    const std::string& checkpointPath,
    const RuntimeLimits& limits) {
    try {
        if (IsQuantizedModelFile(checkpointPath)) {
            return LoadQuantizedModel(checkpointPath, limits);
        }
        return LoadCheckpointUnchecked(checkpointPath, limits);
    } catch (const std::bad_alloc&) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Checkpoint loading allocation failed"));
    } catch (const std::length_error&) {
        return Result<LoadedModel>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Checkpoint loading allocation exceeds maximum size"));
    }
}

Result<Tokenizer> RuntimeModelLoader::LoadTokenizer(
    const std::string& tokenizerPath,
    const ModelConfig& modelConfig) {
    if (tokenizerPath.empty()) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Tokenizer path must not be empty"));
    }
    Result<Tokenizer> tokenizerResult = Tokenizer::Load(tokenizerPath);
    if (!tokenizerResult) {
        return tokenizerResult;
    }
    if (tokenizerResult.Value().GetVocabulary().Size() !=
        modelConfig.vocabularySize) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Tokenizer vocabulary size does not match the model configuration"));
    }
    return tokenizerResult;
}

}  // namespace alaitake
