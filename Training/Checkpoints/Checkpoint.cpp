#include "Training/Checkpoints/Checkpoint.h"

#include "Core/Numerical/TensorShape.h"
#include "Model/ModelFactory.h"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

constexpr std::string_view kCheckpointMagic = "ALAITAKE-CHECKPOINT";
constexpr std::uint32_t kCheckpointVersion = 1U;
constexpr std::size_t kBlockParameterTensorCount = 16U;
constexpr std::size_t kMaximumTensorRank = 8U;
constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

class ByteWriter {
public:
    void WriteU8(std::uint8_t value) {
        mBytes.push_back(value);
    }

    void WriteU32(std::uint32_t value) {
        for (std::size_t shift = 0; shift < 32U; shift += 8U) {
            mBytes.push_back(
                static_cast<std::uint8_t>((value >> shift) & 0xFFU));
        }
    }

    void WriteU64(std::uint64_t value) {
        for (std::size_t shift = 0; shift < 64U; shift += 8U) {
            mBytes.push_back(
                static_cast<std::uint8_t>((value >> shift) & 0xFFU));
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

    const std::vector<std::uint8_t>& Bytes() const noexcept {
        return mBytes;
    }

    std::vector<std::uint8_t>& MutableBytes() noexcept {
        return mBytes;
    }

private:
    std::vector<std::uint8_t> mBytes;
};

class ByteReader {
public:
    explicit ByteReader(const std::vector<std::uint8_t>& bytes)
        : mBytes(bytes) {}

    Status ReadU8(std::uint8_t& value) {
        if (Remaining() < 1U) {
            return Truncated();
        }
        value = mBytes[mOffset];
        ++mOffset;
        return Status::Ok();
    }

    Status ReadU32(std::uint32_t& value) {
        if (Remaining() < 4U) {
            return Truncated();
        }
        value = 0U;
        for (std::size_t index = 0; index < 4U; ++index) {
            value |= static_cast<std::uint32_t>(mBytes[mOffset + index])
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
            value |= static_cast<std::uint64_t>(mBytes[mOffset + index])
                     << static_cast<std::uint64_t>(index * 8U);
        }
        mOffset += 8U;
        return Status::Ok();
    }

    Status ReadF64(double& value) {
        std::uint64_t bits = 0U;
        Status status = ReadU64(bits);
        if (!status) {
            return status;
        }
        value = std::bit_cast<double>(bits);
        return Status::Ok();
    }

    Status ReadBytes(std::size_t count, std::string& destination) {
        if (Remaining() < count) {
            return Truncated();
        }
        destination.clear();
        destination.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            destination.push_back(
                static_cast<char>(mBytes[mOffset + index]));
        }
        mOffset += count;
        return Status::Ok();
    }

    std::size_t Remaining() const noexcept {
        return mBytes.size() - mOffset;
    }

private:
    static Status Truncated() {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint payload is truncated");
    }

    const std::vector<std::uint8_t>& mBytes;
    std::size_t mOffset = 0;
};

std::uint64_t ComputeFnv1a(const std::vector<std::uint8_t>& bytes,
                           std::size_t count) noexcept {
    std::uint64_t hash = kFnvOffsetBasis;
    for (std::size_t index = 0; index < count; ++index) {
        hash ^= static_cast<std::uint64_t>(bytes[index]);
        hash *= kFnvPrime;
    }
    return hash;
}

std::vector<std::vector<std::size_t>> ExpectedParameterShapes(
    const ModelConfig& config) {
    std::vector<std::vector<std::size_t>> shapes;
    const std::size_t layerCount = config.transformerLayers;
    shapes.reserve(6U + layerCount * kBlockParameterTensorCount);
    const std::size_t embeddingDimension = config.embeddingDimension;
    const std::size_t feedForwardDimension = config.feedForwardDimension;
    const std::size_t vocabularySize = config.vocabularySize;
    const std::size_t contextLength = config.contextLength;

    shapes.push_back({vocabularySize, embeddingDimension});
    shapes.push_back({contextLength, embeddingDimension});
    for (std::size_t layer = 0; layer < layerCount; ++layer) {
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension, embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension, embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension, embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension, embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension});
        shapes.push_back({embeddingDimension, feedForwardDimension});
        shapes.push_back({feedForwardDimension});
        shapes.push_back({feedForwardDimension, embeddingDimension});
        shapes.push_back({embeddingDimension});
    }
    shapes.push_back({embeddingDimension});
    shapes.push_back({embeddingDimension});
    shapes.push_back({embeddingDimension, vocabularySize});
    shapes.push_back({vocabularySize});
    return shapes;
}

bool AllFloatingElementsFinite(const Tensor& tensor) {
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

bool AllFloatingElementsNonNegative(const Tensor& tensor) {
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
    Result<TensorShape> shapeResult =
        TensorShape::Create(dimensions);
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

Status ValidateModelConfigForSerialization(const ModelConfig& config) {
    const Status configStatus = config.Validate();
    if (!configStatus) {
        return configStatus;
    }
    if (config.vocabularySize >
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) ||
        config.embeddingDimension >
            static_cast<std::size_t>(
                std::numeric_limits<std::uint32_t>::max()) ||
        config.transformerLayers >
            static_cast<std::size_t>(
                std::numeric_limits<std::uint32_t>::max()) ||
        config.attentionHeadCount >
            static_cast<std::size_t>(
                std::numeric_limits<std::uint32_t>::max()) ||
        config.feedForwardDimension >
            static_cast<std::size_t>(
                std::numeric_limits<std::uint32_t>::max()) ||
        config.contextLength >
            static_cast<std::size_t>(
                std::numeric_limits<std::uint32_t>::max())) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Model configuration dimensions exceed the checkpoint format range");
    }
    return Status::Ok();
}

Status ValidateAdamWConfigForSerialization(const AdamWConfig& config) {
    if (!std::isfinite(config.learningRate) ||
        !(config.learningRate > 0.0)) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint AdamW learningRate must be finite and positive");
    }
    if (!std::isfinite(config.beta1) || config.beta1 < 0.0 ||
        config.beta1 >= 1.0) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint AdamW beta1 must be in [0, 1)");
    }
    if (!std::isfinite(config.beta2) || config.beta2 < 0.0 ||
        config.beta2 >= 1.0) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint AdamW beta2 must be in [0, 1)");
    }
    if (!std::isfinite(config.epsilon) || !(config.epsilon > 0.0)) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint AdamW epsilon must be finite and positive");
    }
    if (!std::isfinite(config.weightDecay) || config.weightDecay < 0.0) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint AdamW weightDecay must be finite and non-negative");
    }
    return Status::Ok();
}

Status ValidateCheckpoint(const Checkpoint& checkpoint) {
    const Status configStatus =
        ValidateModelConfigForSerialization(checkpoint.modelConfig);
    if (!configStatus) {
        return configStatus;
    }
    const std::vector<std::vector<std::size_t>> expectedShapes =
        ExpectedParameterShapes(checkpoint.modelConfig);
    if (checkpoint.parameters.size() != expectedShapes.size()) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint parameter count does not match the model configuration");
    }
    for (std::size_t index = 0; index < checkpoint.parameters.size();
         ++index) {
        const Status layoutStatus = TensorMatchesLayout(
            checkpoint.parameters[index], checkpoint.modelConfig.dataType,
            expectedShapes[index]);
        if (!layoutStatus) {
            return layoutStatus;
        }
        if (!AllFloatingElementsFinite(checkpoint.parameters[index])) {
            return Status::Failure(
                ErrorCode::InvalidArgument,
                "Checkpoint parameter contains a non-finite value");
        }
    }

    const AdamWState& optimizer = checkpoint.optimizerState;
    const Status optimizerConfigStatus =
        ValidateAdamWConfigForSerialization(optimizer.config);
    if (!optimizerConfigStatus) {
        return optimizerConfigStatus;
    }
    if (optimizer.firstMoments.size() != checkpoint.parameters.size() ||
        optimizer.secondMoments.size() != checkpoint.parameters.size() ||
        optimizer.parameterStepCounts.size() != checkpoint.parameters.size()) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint optimizer state does not match the parameter count");
    }
    for (std::size_t index = 0; index < checkpoint.parameters.size();
         ++index) {
        const Status firstStatus = TensorMatchesLayout(
            optimizer.firstMoments[index], checkpoint.modelConfig.dataType,
            expectedShapes[index]);
        if (!firstStatus) {
            return firstStatus;
        }
        const Status secondStatus = TensorMatchesLayout(
            optimizer.secondMoments[index], checkpoint.modelConfig.dataType,
            expectedShapes[index]);
        if (!secondStatus) {
            return secondStatus;
        }
        if (!AllFloatingElementsFinite(optimizer.firstMoments[index]) ||
            !AllFloatingElementsFinite(optimizer.secondMoments[index]) ||
            !AllFloatingElementsNonNegative(
                optimizer.secondMoments[index])) {
            return Status::Failure(
                ErrorCode::InvalidArgument,
                "Checkpoint optimizer moments must be finite and second moments non-negative");
        }
        if (optimizer.parameterStepCounts[index] > optimizer.stepCount) {
            return Status::Failure(
                ErrorCode::InvalidArgument,
                "Checkpoint parameter step count exceeds optimizer step count");
        }
    }
    return Status::Ok();
}

Status WriteTensor(ByteWriter& writer, const Tensor& tensor) {
    if (!IsFloatingDataType(tensor.Type())) {
        return Status::Failure(
            ErrorCode::NotSupported,
            "Checkpoints only serialize Float32 or Float64 tensors");
    }
    if (tensor.Shape().Rank() > kMaximumTensorRank) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint tensor rank exceeds the supported format limit");
    }
    writer.WriteU8(static_cast<std::uint8_t>(tensor.Type()));
    writer.WriteU8(static_cast<std::uint8_t>(tensor.Shape().Rank()));
    for (const std::size_t dimension : tensor.Shape().Dimensions()) {
        writer.WriteU64(static_cast<std::uint64_t>(dimension));
    }
    const std::size_t elementCount = tensor.NumElements();
    if (tensor.IsTyped<float>()) {
        const float* data = tensor.Data<float>();
        for (std::size_t index = 0; index < elementCount; ++index) {
            writer.WriteU32(std::bit_cast<std::uint32_t>(data[index]));
        }
    } else {
        const double* data = tensor.Data<double>();
        for (std::size_t index = 0; index < elementCount; ++index) {
            writer.WriteU64(std::bit_cast<std::uint64_t>(data[index]));
        }
    }
    return Status::Ok();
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
    if (dataType != DataType::Float32 &&
        dataType != DataType::Float64) {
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
    dimensions.reserve(rankValue);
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
    if (tensor.NumElements() != elementCount) {
        return Result<Tensor>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Checkpoint tensor allocation size does not match its shape"));
    }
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

Result<ModelConfig> ReadModelConfig(ByteReader& reader) {
    constexpr std::size_t kDimensionCount = 6U;
    std::uint64_t dimensionValues[kDimensionCount] = {};
    for (std::size_t index = 0; index < kDimensionCount; ++index) {
        const Status status = reader.ReadU64(dimensionValues[index]);
        if (!status) {
            return Result<ModelConfig>::Failure(status);
        }
        if (dimensionValues[index] >
            static_cast<std::uint64_t>(
                std::numeric_limits<std::size_t>::max())) {
            return Result<ModelConfig>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Checkpoint model dimension exceeds size_t range"));
        }
    }
    ModelConfig config;
    config.vocabularySize =
        static_cast<std::size_t>(dimensionValues[0]);
    config.embeddingDimension =
        static_cast<std::size_t>(dimensionValues[1]);
    config.transformerLayers =
        static_cast<std::size_t>(dimensionValues[2]);
    config.attentionHeadCount =
        static_cast<std::size_t>(dimensionValues[3]);
    config.feedForwardDimension =
        static_cast<std::size_t>(dimensionValues[4]);
    config.contextLength =
        static_cast<std::size_t>(dimensionValues[5]);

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
        static_cast<std::uint32_t>(PositionalEncodingType::LearnedAbsolute)) {
        return Result<ModelConfig>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint positional encoding type is not supported"));
    }
    if (activationValue !=
            static_cast<std::uint32_t>(ActivationType::Relu) &&
        activationValue !=
            static_cast<std::uint32_t>(ActivationType::Gelu)) {
        return Result<ModelConfig>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint feed-forward activation type is not supported"));
    }
    config.dataType = static_cast<DataType>(dataTypeValue);
    config.positionalEncoding =
        static_cast<PositionalEncodingType>(positionalValue);
    config.feedForwardActivation =
        static_cast<ActivationType>(activationValue);

    const Status validation = ValidateModelConfigForSerialization(config);
    if (!validation) {
        return Result<ModelConfig>::Failure(validation);
    }
    return Result<ModelConfig>::Success(config);
}

}  // namespace

Status Checkpoint::Save(const std::string& path) const {
    if (path.empty()) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint path must not be empty");
    }
    const Status validation = ValidateCheckpoint(*this);
    if (!validation) {
        return validation;
    }

    ByteWriter writer;
    writer.WriteBytes(kCheckpointMagic);
    writer.WriteU32(kCheckpointVersion);
    writer.WriteU64(static_cast<std::uint64_t>(modelConfig.vocabularySize));
    writer.WriteU64(
        static_cast<std::uint64_t>(modelConfig.embeddingDimension));
    writer.WriteU64(
        static_cast<std::uint64_t>(modelConfig.transformerLayers));
    writer.WriteU64(
        static_cast<std::uint64_t>(modelConfig.attentionHeadCount));
    writer.WriteU64(
        static_cast<std::uint64_t>(modelConfig.feedForwardDimension));
    writer.WriteU64(
        static_cast<std::uint64_t>(modelConfig.contextLength));
    writer.WriteF64(modelConfig.layerNormEpsilon);
    writer.WriteF64(modelConfig.initializationStandardDeviation);
    writer.WriteU32(static_cast<std::uint32_t>(modelConfig.dataType));
    writer.WriteU32(
        static_cast<std::uint32_t>(modelConfig.positionalEncoding));
    writer.WriteU32(
        static_cast<std::uint32_t>(modelConfig.feedForwardActivation));

    writer.WriteU64(static_cast<std::uint64_t>(parameters.size()));
    for (const Tensor& parameter : parameters) {
        const Status status = WriteTensor(writer, parameter);
        if (!status) {
            return status;
        }
    }

    writer.WriteF64(optimizerState.config.learningRate);
    writer.WriteF64(optimizerState.config.beta1);
    writer.WriteF64(optimizerState.config.beta2);
    writer.WriteF64(optimizerState.config.epsilon);
    writer.WriteF64(optimizerState.config.weightDecay);
    writer.WriteU64(
        static_cast<std::uint64_t>(optimizerState.stepCount));
    writer.WriteU64(
        static_cast<std::uint64_t>(optimizerState.firstMoments.size()));
    for (std::size_t index = 0; index < parameters.size(); ++index) {
        Status status =
            WriteTensor(writer, optimizerState.firstMoments[index]);
        if (!status) {
            return status;
        }
        status = WriteTensor(writer, optimizerState.secondMoments[index]);
        if (!status) {
            return status;
        }
        writer.WriteU64(static_cast<std::uint64_t>(
            optimizerState.parameterStepCounts[index]));
    }
    writer.WriteU64(static_cast<std::uint64_t>(globalStep));

    const std::uint64_t checksum =
        ComputeFnv1a(writer.Bytes(), writer.Bytes().size());
    writer.WriteU64(checksum);

    const std::string temporaryPath = path + ".tmp";
    {
        std::ofstream file(temporaryPath,
                           std::ios::binary | std::ios::trunc);
        if (!file) {
            return Status::Failure(
                ErrorCode::IoFailure,
                "Unable to open checkpoint file for writing: " +
                    temporaryPath);
        }
        const std::vector<std::uint8_t>& bytes = writer.Bytes();
        file.write(
            reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
        if (!file) {
            return Status::Failure(
                ErrorCode::IoFailure,
                "Unable to write checkpoint file: " + temporaryPath);
        }
        file.close();
        if (file.fail()) {
            return Status::Failure(
                ErrorCode::IoFailure,
                "Unable to close checkpoint file: " + temporaryPath);
        }
    }

    std::error_code renameError;
    std::filesystem::rename(temporaryPath, path, renameError);
    if (renameError) {
        std::error_code removeError;
        std::filesystem::remove(path, removeError);
        renameError.clear();
        std::filesystem::rename(temporaryPath, path, renameError);
        if (renameError) {
            std::error_code cleanupError;
            std::filesystem::remove(temporaryPath, cleanupError);
            return Status::Failure(
                ErrorCode::IoFailure,
                "Unable to move checkpoint into place: " +
                    path);
        }
    }
    return Status::Ok();
}

Result<Checkpoint> Checkpoint::Load(const std::string& path) {
    if (path.empty()) {
        return Result<Checkpoint>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint path must not be empty"));
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return Result<Checkpoint>::Failure(Status::Failure(
            ErrorCode::IoFailure,
            "Unable to open checkpoint file: " + path));
    }
    const std::streampos endPosition = file.tellg();
    if (endPosition < std::streampos(0)) {
        return Result<Checkpoint>::Failure(Status::Failure(
            ErrorCode::IoFailure,
            "Unable to determine checkpoint file size: " + path));
    }
    const std::size_t fileSize =
        static_cast<std::size_t>(endPosition);
    if (fileSize < kCheckpointMagic.size() + 4U + 8U) {
        return Result<Checkpoint>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint file is too small to be valid"));
    }
    std::vector<std::uint8_t> bytes(fileSize);
    file.seekg(0, std::ios::beg);
    file.read(reinterpret_cast<char*>(bytes.data()),
              static_cast<std::streamsize>(fileSize));
    if (!file) {
        return Result<Checkpoint>::Failure(Status::Failure(
            ErrorCode::IoFailure,
            "Unable to read checkpoint file: " + path));
    }

    const std::size_t payloadSize = fileSize - 8U;
    std::uint64_t storedChecksum = 0U;
    for (std::size_t index = 0; index < 8U; ++index) {
        storedChecksum |=
            static_cast<std::uint64_t>(bytes[payloadSize + index])
            << static_cast<std::uint64_t>(index * 8U);
    }
    const std::uint64_t computedChecksum =
        ComputeFnv1a(bytes, payloadSize);
    if (storedChecksum != computedChecksum) {
        return Result<Checkpoint>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint checksum does not match its contents"));
    }

    std::vector<std::uint8_t> payload(bytes.begin(),
                                      bytes.begin() +
                                          static_cast<std::ptrdiff_t>(
                                              payloadSize));
    ByteReader reader(payload);
    std::string magic;
    Status status = reader.ReadBytes(kCheckpointMagic.size(), magic);
    if (!status) {
        return Result<Checkpoint>::Failure(status);
    }
    if (magic != kCheckpointMagic) {
        return Result<Checkpoint>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint magic header does not match"));
    }
    std::uint32_t version = 0U;
    status = reader.ReadU32(version);
    if (!status) {
        return Result<Checkpoint>::Failure(status);
    }
    if (version != kCheckpointVersion) {
        return Result<Checkpoint>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint version is not supported"));
    }

    Result<ModelConfig> modelConfigResult = ReadModelConfig(reader);
    if (!modelConfigResult) {
        return Result<Checkpoint>::Failure(modelConfigResult.Error());
    }
    Checkpoint checkpoint;
    checkpoint.modelConfig = modelConfigResult.Value();
    const std::vector<std::vector<std::size_t>> expectedShapes =
        ExpectedParameterShapes(checkpoint.modelConfig);

    std::uint64_t parameterCount = 0U;
    status = reader.ReadU64(parameterCount);
    if (!status) {
        return Result<Checkpoint>::Failure(status);
    }
    if (parameterCount != expectedShapes.size()) {
        return Result<Checkpoint>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint parameter count does not match the model configuration"));
    }
    checkpoint.parameters.reserve(
        static_cast<std::size_t>(parameterCount));
    for (std::size_t index = 0;
         index < static_cast<std::size_t>(parameterCount); ++index) {
        Result<Tensor> tensor = ReadTensor(reader);
        if (!tensor) {
            return Result<Checkpoint>::Failure(tensor.Error());
        }
        const Status layoutStatus = TensorMatchesLayout(
            tensor.Value(), checkpoint.modelConfig.dataType,
            expectedShapes[index]);
        if (!layoutStatus) {
            return Result<Checkpoint>::Failure(layoutStatus);
        }
        checkpoint.parameters.push_back(std::move(tensor).Value());
    }

    AdamWState& optimizer = checkpoint.optimizerState;
    status = reader.ReadF64(optimizer.config.learningRate);
    if (!status) {
        return Result<Checkpoint>::Failure(status);
    }
    status = reader.ReadF64(optimizer.config.beta1);
    if (!status) {
        return Result<Checkpoint>::Failure(status);
    }
    status = reader.ReadF64(optimizer.config.beta2);
    if (!status) {
        return Result<Checkpoint>::Failure(status);
    }
    status = reader.ReadF64(optimizer.config.epsilon);
    if (!status) {
        return Result<Checkpoint>::Failure(status);
    }
    status = reader.ReadF64(optimizer.config.weightDecay);
    if (!status) {
        return Result<Checkpoint>::Failure(status);
    }
    const Status optimizerConfigStatus =
        ValidateAdamWConfigForSerialization(optimizer.config);
    if (!optimizerConfigStatus) {
        return Result<Checkpoint>::Failure(optimizerConfigStatus);
    }
    std::uint64_t optimizerStepCount = 0U;
    status = reader.ReadU64(optimizerStepCount);
    if (!status) {
        return Result<Checkpoint>::Failure(status);
    }
    optimizer.stepCount = static_cast<std::size_t>(optimizerStepCount);
    std::uint64_t stateCount = 0U;
    status = reader.ReadU64(stateCount);
    if (!status) {
        return Result<Checkpoint>::Failure(status);
    }
    if (stateCount != parameterCount) {
        return Result<Checkpoint>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint optimizer state count does not match the parameter count"));
    }
    optimizer.firstMoments.reserve(static_cast<std::size_t>(stateCount));
    optimizer.secondMoments.reserve(static_cast<std::size_t>(stateCount));
    optimizer.parameterStepCounts.reserve(
        static_cast<std::size_t>(stateCount));
    for (std::size_t index = 0;
         index < static_cast<std::size_t>(stateCount); ++index) {
        Result<Tensor> firstMoment = ReadTensor(reader);
        if (!firstMoment) {
            return Result<Checkpoint>::Failure(firstMoment.Error());
        }
        const Status firstLayout = TensorMatchesLayout(
            firstMoment.Value(), checkpoint.modelConfig.dataType,
            expectedShapes[index]);
        if (!firstLayout) {
            return Result<Checkpoint>::Failure(firstLayout);
        }
        Result<Tensor> secondMoment = ReadTensor(reader);
        if (!secondMoment) {
            return Result<Checkpoint>::Failure(secondMoment.Error());
        }
        const Status secondLayout = TensorMatchesLayout(
            secondMoment.Value(), checkpoint.modelConfig.dataType,
            expectedShapes[index]);
        if (!secondLayout) {
            return Result<Checkpoint>::Failure(secondLayout);
        }
        std::uint64_t parameterStepCount = 0U;
        status = reader.ReadU64(parameterStepCount);
        if (!status) {
            return Result<Checkpoint>::Failure(status);
        }
        optimizer.firstMoments.push_back(
            std::move(firstMoment).Value());
        optimizer.secondMoments.push_back(
            std::move(secondMoment).Value());
        optimizer.parameterStepCounts.push_back(
            static_cast<std::size_t>(parameterStepCount));
    }
    std::uint64_t globalStep = 0U;
    status = reader.ReadU64(globalStep);
    if (!status) {
        return Result<Checkpoint>::Failure(status);
    }
    checkpoint.globalStep = static_cast<std::size_t>(globalStep);
    if (reader.Remaining() != 0U) {
        return Result<Checkpoint>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Checkpoint contains unexpected trailing bytes"));
    }
    const Status validation = ValidateCheckpoint(checkpoint);
    if (!validation) {
        return Result<Checkpoint>::Failure(validation);
    }
    return Result<Checkpoint>::Success(std::move(checkpoint));
}

Result<AlaitakeModel> Checkpoint::RestoreModel() const {
    const Status validation = ValidateCheckpoint(*this);
    if (!validation) {
        return Result<AlaitakeModel>::Failure(validation);
    }
    Result<AlaitakeModel> modelResult =
        ModelFactory::Create(modelConfig, 0U);
    if (!modelResult) {
        return Result<AlaitakeModel>::Failure(modelResult.Error());
    }
    AlaitakeModel model = std::move(modelResult).Value();
    std::vector<Tensor*> modelParameters = model.MutableParameterTensors();
    if (modelParameters.size() != parameters.size()) {
        return Result<AlaitakeModel>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Restored model parameter count does not match the checkpoint"));
    }
    for (std::size_t index = 0; index < modelParameters.size(); ++index) {
        if (modelParameters[index] == nullptr) {
            return Result<AlaitakeModel>::Failure(Status::Failure(
                ErrorCode::InternalError,
                "Model returned a null parameter tensor"));
        }
        const Tensor& source = parameters[index];
        Tensor& destination = *modelParameters[index];
        if (source.Type() != destination.Type() ||
            !(source.Shape() == destination.Shape())) {
            return Result<AlaitakeModel>::Failure(Status::Failure(
                ErrorCode::InternalError,
                "Restored model parameter layout does not match the checkpoint"));
        }
    }
    for (std::size_t index = 0; index < modelParameters.size(); ++index) {
        *modelParameters[index] = parameters[index];
    }
    return Result<AlaitakeModel>::Success(std::move(model));
}

}  // namespace alaitake
