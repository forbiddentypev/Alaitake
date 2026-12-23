#include "Runtime/Quantization/QuantizedModelFile.h"

#include "Model/ModelFactory.h"
#include "Model/Parameters/ParameterLayout.h"
#include "Runtime/Memory/RuntimeMemory.h"
#include "Runtime/Quantization/Int8WeightQuantization.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace alaitake {
namespace {

constexpr std::string_view kMagic = "ALAQINT8";
constexpr std::uint32_t kVersion = 1U;
constexpr std::uint64_t kHashBasis = 14695981039346656037ULL;
constexpr std::uint64_t kHashPrime = 1099511628211ULL;

void HashByte(std::uint64_t& hash, std::uint8_t byte) noexcept {
    hash = (hash ^ byte) * kHashPrime;
}

class Writer {
public:
    explicit Writer(std::ostream& stream) : mStream(stream) {}
    void Unsigned(std::uint64_t value, std::size_t bytes) {
        for (std::size_t i = 0U; i < bytes; ++i) {
            const auto byte = static_cast<std::uint8_t>((value >> (8U * i)) & 0xffU);
            mStream.put(static_cast<char>(byte));
            HashByte(mHash, byte);
        }
    }
    void Double(double value) { Unsigned(std::bit_cast<std::uint64_t>(value), 8U); }
    void Finish() {
        const std::uint64_t checksum = mHash;
        Unsigned(checksum, 8U);
    }
private:
    std::ostream& mStream;
    std::uint64_t mHash = kHashBasis;
};

class Reader {
public:
    explicit Reader(std::istream& stream) : mStream(stream) {}
    bool Unsigned(std::uint64_t& value, std::size_t bytes, bool hash = true) {
        value = 0U;
        for (std::size_t i = 0U; i < bytes; ++i) {
            const int byte = mStream.get();
            if (byte == std::char_traits<char>::eof()) return false;
            if (hash) HashByte(mHash, static_cast<std::uint8_t>(byte));
            value |= static_cast<std::uint64_t>(static_cast<unsigned char>(byte)) << (8U * i);
        }
        return true;
    }
    bool Double(double& value) {
        std::uint64_t bits = 0U;
        if (!Unsigned(bits, 8U)) return false;
        value = std::bit_cast<double>(bits);
        return std::isfinite(value);
    }
    bool Finish() {
        std::uint64_t checksum = 0U;
        return Unsigned(checksum, 8U, false) && checksum == mHash;
    }
private:
    std::istream& mStream;
    std::uint64_t mHash = kHashBasis;
};

Status Invalid() {
    return Status::Failure(ErrorCode::InvalidArgument, "Invalid or incomplete quantized model file");
}

void WriteConfig(Writer& writer, const ModelConfig& c) {
    for (const std::size_t value : {c.vocabularySize, c.embeddingDimension,
             c.transformerLayers, c.attentionHeadCount, c.feedForwardDimension,
             c.contextLength}) writer.Unsigned(value, 8U);
    writer.Double(c.layerNormEpsilon);
    writer.Double(c.initializationStandardDeviation);
    writer.Unsigned(static_cast<std::uint32_t>(c.dataType), 4U);
    writer.Unsigned(static_cast<std::uint32_t>(c.positionalEncoding), 4U);
    writer.Unsigned(static_cast<std::uint32_t>(c.feedForwardActivation), 4U);
}

bool ReadConfig(Reader& reader, ModelConfig& c) {
    std::array<std::size_t*, 6> dimensions = {&c.vocabularySize, &c.embeddingDimension,
        &c.transformerLayers, &c.attentionHeadCount, &c.feedForwardDimension, &c.contextLength};
    for (std::size_t* dimension : dimensions) {
        std::uint64_t value = 0U;
        if (!reader.Unsigned(value, 8U) || value > std::numeric_limits<std::size_t>::max()) return false;
        *dimension = static_cast<std::size_t>(value);
    }
    std::uint64_t type = 0U, positional = 0U, activation = 0U;
    if (!reader.Double(c.layerNormEpsilon) || !reader.Double(c.initializationStandardDeviation) ||
        !reader.Unsigned(type, 4U) || !reader.Unsigned(positional, 4U) ||
        !reader.Unsigned(activation, 4U)) return false;
    if ((type != static_cast<std::uint32_t>(DataType::Float32) &&
         type != static_cast<std::uint32_t>(DataType::Float64)) ||
        positional != static_cast<std::uint32_t>(PositionalEncodingType::LearnedAbsolute) ||
        activation > static_cast<std::uint32_t>(ActivationType::Gelu)) return false;
    c.dataType = static_cast<DataType>(type);
    c.positionalEncoding = static_cast<PositionalEncodingType>(positional);
    c.feedForwardActivation = static_cast<ActivationType>(activation);
    return c.Validate().IsOk();
}

Status WriteParameter(Writer& writer, const Tensor& tensor) {
    if (tensor.Shape().Rank() == 2U) {
        auto quantized = QuantizeMatrixInt8PerRow(tensor);
        if (!quantized) return quantized.Error();
        for (double scale : quantized.Value().scales) writer.Double(scale);
        for (std::int8_t value : quantized.Value().values)
            writer.Unsigned(std::bit_cast<std::uint8_t>(value), 1U);
    } else {
        for (std::size_t i = 0U; i < tensor.NumElements(); ++i) {
            if (tensor.Type() == DataType::Float32) {
                const float value = tensor.Data<float>()[i];
                if (!std::isfinite(value)) return Invalid();
                writer.Unsigned(std::bit_cast<std::uint32_t>(value), 4U);
            } else {
                const double value = tensor.Data<double>()[i];
                if (!std::isfinite(value)) return Invalid();
                writer.Double(value);
            }
        }
    }
    return Status::Ok();
}

Status ReadParameter(Reader& reader, Tensor& tensor) {
    if (tensor.Shape().Rank() == 2U) {
        const std::size_t rows = tensor.Shape().Dimension(0);
        const std::size_t columns = tensor.Shape().Dimension(1);
        std::vector<double> scales(rows);
        for (double& scale : scales) if (!reader.Double(scale) || scale < 0.0) return Invalid();
        for (std::size_t i = 0U; i < tensor.NumElements(); ++i) {
            std::uint64_t bits = 0U;
            if (!reader.Unsigned(bits, 1U)) return Invalid();
            const auto q = std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(bits));
            if (q == -128) return Invalid();
            const double value = static_cast<double>(q) * scales[i / columns];
            if (!std::isfinite(value) || (tensor.Type() == DataType::Float32 &&
                std::abs(value) > std::numeric_limits<float>::max())) return Invalid();
            if (tensor.Type() == DataType::Float32) tensor.Data<float>()[i] = static_cast<float>(value);
            else tensor.Data<double>()[i] = value;
        }
    } else {
        for (std::size_t i = 0U; i < tensor.NumElements(); ++i) {
            if (tensor.Type() == DataType::Float32) {
                std::uint64_t bits = 0U;
                if (!reader.Unsigned(bits, 4U)) return Invalid();
                const float value = std::bit_cast<float>(static_cast<std::uint32_t>(bits));
                if (!std::isfinite(value)) return Invalid();
                tensor.Data<float>()[i] = value;
            } else {
                double value = 0.0;
                if (!reader.Double(value)) return Invalid();
                tensor.Data<double>()[i] = value;
            }
        }
    }
    return Status::Ok();
}

}  // namespace

bool IsQuantizedModelFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    std::array<char, kMagic.size()> magic{};
    return file.read(magic.data(), static_cast<std::streamsize>(magic.size())) &&
           std::string_view(magic.data(), magic.size()) == kMagic;
}

Status SaveQuantizedModel(const LoadedModel& model, const std::string& path) {
    if (path.empty()) return Invalid();
    std::error_code error;
    if (std::filesystem::exists(path, error) || error)
        return Status::Failure(ErrorCode::IoFailure, "Output path exists or cannot be checked: " + path);
    try {
        std::ofstream file(path, std::ios::binary | std::ios::out);
        if (!file) return Status::Failure(ErrorCode::IoFailure, "Cannot create quantized model: " + path);
        file.write(kMagic.data(), static_cast<std::streamsize>(kMagic.size()));
        Writer writer(file);
        writer.Unsigned(kVersion, 4U);
        WriteConfig(writer, model.model.Configuration());
        writer.Unsigned(model.info.globalStep, 8U);
        for (const Tensor* tensor : model.model.ParameterTensors()) {
            const Status status = WriteParameter(writer, *tensor);
            if (!status) { file.close(); std::filesystem::remove(path, error); return status; }
        }
        writer.Finish();
        file.close();
        if (!file) {
            std::filesystem::remove(path, error);
            return Status::Failure(ErrorCode::IoFailure, "Unable to finish quantized model: " + path);
        }
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        std::filesystem::remove(path, error);
        return Status::Failure(ErrorCode::OutOfMemory, "Quantized model export allocation failed");
    }
}

Result<LoadedModel> LoadQuantizedModel(const std::string& path, const RuntimeLimits& limits) {
    try {
        const Status valid = ValidateRuntimeLimits(limits);
        if (!valid) return Result<LoadedModel>::Failure(valid);
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) return Result<LoadedModel>::Failure(Status::Failure(ErrorCode::IoFailure, "Cannot open quantized model: " + path));
        const std::streampos end = file.tellg();
        if (end < 0) return Result<LoadedModel>::Failure(Invalid());
        const auto size = static_cast<std::size_t>(end);
        if (size > limits.maximumCheckpointBytes)
            return Result<LoadedModel>::Failure(Status::Failure(ErrorCode::OutOfMemory, "Quantized model exceeds file size limit"));
        file.seekg(0);
        std::array<char, kMagic.size()> magic{};
        if (!file.read(magic.data(), static_cast<std::streamsize>(magic.size())) ||
            std::string_view(magic.data(), magic.size()) != kMagic) return Result<LoadedModel>::Failure(Invalid());
        Reader reader(file);
        std::uint64_t version = 0U, step = 0U;
        ModelConfig config;
        if (!reader.Unsigned(version, 4U) || version != kVersion ||
            !ReadConfig(reader, config) || !reader.Unsigned(step, 8U))
            return Result<LoadedModel>::Failure(Invalid());
        // Every layer requires at least one byte in the file. Bound layout
        // construction before computing the memory plan.
        if (config.transformerLayers > size / 16U) return Result<LoadedModel>::Failure(Invalid());
        auto plan = PlanInferenceMemory(config, limits);
        if (!plan) return Result<LoadedModel>::Failure(plan.Error());
        auto model = ModelFactory::Create(config, 0U);
        if (!model) return Result<LoadedModel>::Failure(model.Error());
        for (Tensor* tensor : model.Value().MutableParameterTensors()) {
            const Status status = ReadParameter(reader, *tensor);
            if (!status) return Result<LoadedModel>::Failure(status);
        }
        if (!reader.Finish() || file.peek() != std::char_traits<char>::eof() || file.bad())
            return Result<LoadedModel>::Failure(Invalid());
        LoadedModelInfo info;
        info.configuration = config;
        info.parameterCount = model.Value().ParameterCount();
        info.parameterBytes = plan.Value().parameterBytes;
        info.checkpointBytes = size;
        info.globalStep = step;
        return Result<LoadedModel>::Success(LoadedModel{std::move(model).Value(), info});
    } catch (const std::bad_alloc&) {
        return Result<LoadedModel>::Failure(Status::Failure(ErrorCode::OutOfMemory, "Quantized model allocation failed"));
    } catch (const std::length_error&) {
        return Result<LoadedModel>::Failure(Status::Failure(ErrorCode::OutOfMemory, "Quantized model allocation exceeds maximum size"));
    }
}

}  // namespace alaitake
