#include "Core/Status.h"
#include "Runtime/Core/RuntimeTypes.h"
#include "Runtime/Inference/InferenceEngine.h"
#include "Runtime/Memory/ProcessMemory.h"
#include "Runtime/Memory/RuntimeMemory.h"
#include "Runtime/ModelLoader/RuntimeModelLoader.h"
#include "Runtime/Quantization/Int8WeightQuantization.h"
#include "Runtime/Quantization/QuantizedModelFile.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct CommandOptions {
    std::string checkpointPath;
    std::string tokenizerPath;
    std::string prompt;
    std::string outputPath;

    std::size_t maxNewTokens = 40U;
    double temperature = 0.0;
    std::size_t topK = 0U;
    double topP = 1.0;
    std::uint64_t seed = 20261223ULL;
    std::size_t samples = 1U;
    std::size_t runs = 3U;
    std::size_t warmup = 0U;
    bool stopOnEndOfSequence = true;
    bool allowSpecialTokens = false;
    alaitake::ContextOverflowPolicy contextOverflow =
        alaitake::ContextOverflowPolicy::TruncateOldest;
    std::vector<alaitake::TokenId> stopTokenIds;

    std::size_t maximumCheckpointMegabytes = 0U;
    std::size_t maximumMemoryMegabytes = 0U;
};

template <typename T>
bool ParseUnsigned(std::string_view text, T& value) {
    if (text.empty()) {
        return false;
    }
    const char* begin = text.data();
    const char* end = begin + text.size();
    T parsed = 0;
    const std::from_chars_result result = std::from_chars(begin, end, parsed);
    if (result.ec != std::errc{} || result.ptr != end) {
        return false;
    }
    value = parsed;
    return true;
}

bool ParseDouble(std::string_view text, double& value) {
    if (text.empty()) {
        return false;
    }
    const char* begin = text.data();
    const char* end = begin + text.size();
    double parsed = 0.0;
    const std::from_chars_result result =
        std::from_chars(begin, end, parsed);
    if (result.ec != std::errc{} || result.ptr != end ||
        !std::isfinite(parsed)) {
        return false;
    }
    value = parsed;
    return true;
}

void PrintUsage(std::ostream& output) {
    output << "Usage:\n"
           << "  RuntimeTool generate --checkpoint <path> --tokenizer <path>"
              " --prompt <text> [options]\n"
           << "  RuntimeTool inspect --checkpoint <path> [--tokenizer <path>]"
              " [options]\n"
           << "  RuntimeTool benchmark --checkpoint <path> --tokenizer <path>"
              " --prompt <text> [options]\n"
           << "  RuntimeTool quantize-study --checkpoint <path>"
              " --tokenizer <path> --prompt <text> [options]\n"
           << "  RuntimeTool quantize-export --checkpoint <path> --output <new path>\n"
           << "  RuntimeTool --help\n"
           << "\nGeneration options:\n"
           << "  --max-new-tokens <n>      Maximum tokens to generate\n"
           << "  --temperature <value>     0 is greedy, >0 samples\n"
           << "  --top-k <n>               0 disables top-k filtering\n"
           << "  --top-p <value>           Nucleus probability in (0, 1]\n"
           << "  --seed <n>                Sampling seed\n"
           << "  --stop-token-id <id>      Additional stop token ID (repeatable)\n"
           << "  --no-stop-on-eos          Disable default EOS stopping\n"
           << "  --allow-special-tokens    Permit non-stop special tokens\n"
           << "  --context-policy <reject|truncate>\n"
           << "  --samples <n>             Number of generate samples\n"
           << "  --runs <n>                Number of benchmark runs\n"
           << "  --warmup <n>              Unmeasured benchmark runs\n"
           << "  --checkpoint-limit-mb <n> Maximum checkpoint file size\n"
           << "  --memory-limit-mb <n>     Maximum planned inference memory\n";
}

bool ParseOption(const std::string& flag,
                 const std::string& value,
                 CommandOptions& options) {
    if (flag == "--checkpoint") {
        options.checkpointPath = value;
    } else if (flag == "--tokenizer") {
        options.tokenizerPath = value;
    } else if (flag == "--prompt") {
        options.prompt = value;
    } else if (flag == "--output") {
        options.outputPath = value;
    } else if (flag == "--max-new-tokens") {
        if (!ParseUnsigned(value, options.maxNewTokens)) {
            return false;
        }
    } else if (flag == "--temperature") {
        if (!ParseDouble(value, options.temperature)) {
            return false;
        }
    } else if (flag == "--top-k") {
        if (!ParseUnsigned(value, options.topK)) {
            return false;
        }
    } else if (flag == "--top-p") {
        if (!ParseDouble(value, options.topP)) {
            return false;
        }
    } else if (flag == "--seed") {
        if (!ParseUnsigned(value, options.seed)) {
            return false;
        }
    } else if (flag == "--stop-token-id") {
        alaitake::TokenId token = 0U;
        if (!ParseUnsigned(value, token)) {
            return false;
        }
        options.stopTokenIds.push_back(token);
    } else if (flag == "--no-stop-on-eos") {
        if (value != "true" && value != "1") {
            return false;
        }
        options.stopOnEndOfSequence = false;
    } else if (flag == "--allow-special-tokens") {
        if (value != "true" && value != "1") {
            return false;
        }
        options.allowSpecialTokens = true;
    } else if (flag == "--context-policy") {
        if (value == "reject") {
            options.contextOverflow =
                alaitake::ContextOverflowPolicy::Reject;
        } else if (value == "truncate") {
            options.contextOverflow =
                alaitake::ContextOverflowPolicy::TruncateOldest;
        } else {
            return false;
        }
    } else if (flag == "--samples") {
        if (!ParseUnsigned(value, options.samples)) {
            return false;
        }
    } else if (flag == "--runs") {
        if (!ParseUnsigned(value, options.runs)) {
            return false;
        }
    } else if (flag == "--warmup") {
        if (!ParseUnsigned(value, options.warmup)) {
            return false;
        }
    } else if (flag == "--checkpoint-limit-mb") {
        if (!ParseUnsigned(value, options.maximumCheckpointMegabytes) ||
            options.maximumCheckpointMegabytes >
                std::numeric_limits<std::size_t>::max() /
                    (1024ULL * 1024ULL)) {
            return false;
        }
    } else if (flag == "--memory-limit-mb") {
        if (!ParseUnsigned(value, options.maximumMemoryMegabytes) ||
            options.maximumMemoryMegabytes >
                std::numeric_limits<std::size_t>::max() /
                    (1024ULL * 1024ULL)) {
            return false;
        }
    } else {
        return false;
    }
    return true;
}

bool ParseArguments(int argc,
                    char** argv,
                    CommandOptions& options) {
    for (int index = 2; index < argc; ++index) {
        const std::string flag(argv[index]);
        if (flag == "--no-stop-on-eos" ||
            flag == "--allow-special-tokens") {
            const std::string value = "true";
            if (!ParseOption(flag, value, options)) {
                std::cerr << "Error: invalid option: " << flag << "\n";
                return false;
            }
            continue;
        }
        if (index + 1 >= argc) {
            std::cerr << "Error: missing value for " << flag << "\n";
            return false;
        }
        const std::string value(argv[++index]);
        if (!ParseOption(flag, value, options)) {
            std::cerr << "Error: invalid option or value: " << flag << " "
                      << value << "\n";
            return false;
        }
    }
    return true;
}

alaitake::RuntimeLimits BuildLimits(const CommandOptions& options) {
    alaitake::RuntimeLimits limits;
    if (options.maximumCheckpointMegabytes != 0U) {
        limits.maximumCheckpointBytes =
            options.maximumCheckpointMegabytes * 1024ULL * 1024ULL;
    }
    if (options.maximumMemoryMegabytes != 0U) {
        limits.maximumMemoryBytes =
            options.maximumMemoryMegabytes * 1024ULL * 1024ULL;
    }
    return limits;
}

alaitake::GenerationOptions BuildGenerationOptions(
    const CommandOptions& options,
    std::size_t sampleIndex) {
    alaitake::GenerationOptions generation;
    generation.maxNewTokens = options.maxNewTokens;
    generation.temperature = options.temperature;
    generation.topK = options.topK;
    generation.topP = options.topP;
    generation.seed = options.seed + static_cast<std::uint64_t>(sampleIndex);
    generation.stopOnEndOfSequence = options.stopOnEndOfSequence;
    generation.allowSpecialTokens = options.allowSpecialTokens;
    generation.stopTokenIds = options.stopTokenIds;
    generation.contextOverflow = options.contextOverflow;
    return generation;
}

double MiB(std::uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

void PrintMemoryPlan(const alaitake::RuntimeMemoryPlan& plan) {
    std::cout << "Runtime memory plan:\n"
              << "  parameter_bytes=" << plan.parameterBytes << '\n'
              << "  key_value_cache_bytes=" << plan.keyValueCacheBytes << '\n'
              << "  workspace_bytes_estimate=" << plan.workspaceBytesEstimate
              << '\n'
              << "  total_bytes=" << plan.TotalBytes() << '\n';
}

int InspectCommand(const CommandOptions& options) {
    const alaitake::RuntimeLimits limits = BuildLimits(options);
    alaitake::Result<alaitake::LoadedModel> loaded =
        alaitake::RuntimeModelLoader::LoadCheckpoint(
            options.checkpointPath, limits);
    if (!loaded) {
        std::cerr << "Error: " << loaded.Error().ToString() << "\n";
        return 1;
    }
    const alaitake::LoadedModelInfo& info = loaded.Value().info;
    std::cout << "Checkpoint: " << options.checkpointPath << '\n'
              << "checkpoint_bytes=" << info.checkpointBytes << '\n'
              << "global_step=" << info.globalStep << '\n'
              << "parameter_count=" << info.parameterCount << '\n'
              << "parameter_bytes=" << info.parameterBytes << '\n'
              << "vocabulary_size=" << info.configuration.vocabularySize << '\n'
              << "embedding_dimension="
              << info.configuration.embeddingDimension << '\n'
              << "transformer_layers="
              << info.configuration.transformerLayers << '\n'
              << "attention_head_count="
              << info.configuration.attentionHeadCount << '\n'
              << "feed_forward_dimension="
              << info.configuration.feedForwardDimension << '\n'
              << "context_length=" << info.configuration.contextLength << '\n';
    if (!options.tokenizerPath.empty()) {
        alaitake::Result<alaitake::Tokenizer> tokenizer =
            alaitake::RuntimeModelLoader::LoadTokenizer(
                options.tokenizerPath, info.configuration);
        if (!tokenizer) {
            std::cerr << "Error: " << tokenizer.Error().ToString() << "\n";
            return 1;
        }
        std::cout << "tokenizer_vocabulary_size="
                  << tokenizer.Value().GetVocabulary().Size() << '\n'
                  << "tokenizer_merges="
                  << tokenizer.Value().GetMerges().size() << '\n';
    }
    alaitake::Result<alaitake::RuntimeMemoryPlan> plan =
        alaitake::PlanInferenceMemory(info.configuration, limits);
    if (!plan) {
        std::cerr << "Error: " << plan.Error().ToString() << "\n";
        return 1;
    }
    PrintMemoryPlan(plan.Value());
    return 0;
}

int GenerateCommand(const CommandOptions& options) {
    if (options.samples == 0U) {
        std::cerr << "Error: --samples must be greater than zero\n";
        return 1;
    }
    const alaitake::RuntimeLimits limits = BuildLimits(options);
    alaitake::Result<alaitake::InferenceEngine> engine =
        alaitake::InferenceEngine::Load(options.checkpointPath,
                                        options.tokenizerPath, limits);
    if (!engine) {
        std::cerr << "Error: " << engine.Error().ToString() << "\n";
        return 1;
    }
    for (std::size_t sample = 0; sample < options.samples; ++sample) {
        const alaitake::GenerationOptions generation =
            BuildGenerationOptions(options, sample);
        alaitake::Result<alaitake::GenerationResult> result =
            engine.Value().Generate(options.prompt, generation);
        if (!result) {
            std::cerr << "Error: " << result.Error().ToString() << "\n";
            return 1;
        }
        const alaitake::GenerationResult& value = result.Value();
        std::cout << "=== Sample " << (sample + 1U) << " ===\n"
                  << "Prompt token count: " << value.promptTokenIds.size()
                  << '\n'
                  << "Generated token count: "
                  << value.generatedTokenIds.size() << '\n'
                  << "Stop reason: " << alaitake::ToString(value.stopReason)
                  << '\n'
                  << "Final context tokens: " << value.finalContextTokens
                  << '\n'
                  << "Model forward calls: " << value.modelForwardCalls
                  << '\n'
                  << "Generated text:\n"
                  << value.generatedText << '\n';
    }
    return 0;
}

int BenchmarkCommand(const CommandOptions& options) {
    if (options.runs == 0U) {
        std::cerr << "Error: --runs must be greater than zero\n";
        return 1;
    }
    const alaitake::RuntimeLimits limits = BuildLimits(options);
    const alaitake::ProcessMemoryUsage before =
        alaitake::QueryProcessMemoryUsage();
    const auto loadStart = std::chrono::steady_clock::now();
    alaitake::Result<alaitake::InferenceEngine> engine =
        alaitake::InferenceEngine::Load(options.checkpointPath,
                                        options.tokenizerPath, limits);
    const auto loadEnd = std::chrono::steady_clock::now();
    if (!engine) {
        std::cerr << "Error: " << engine.Error().ToString() << "\n";
        return 1;
    }
    const double loadMilliseconds =
        std::chrono::duration<double, std::milli>(loadEnd - loadStart).count();
    const alaitake::ProcessMemoryUsage afterLoad =
        alaitake::QueryProcessMemoryUsage();

    std::cout << std::fixed << std::setprecision(3)
              << "Checkpoint bytes: "
              << engine.Value().ModelInfo().checkpointBytes << '\n'
              << "Parameter count: "
              << engine.Value().ModelInfo().parameterCount << '\n'
              << "Load time ms: " << loadMilliseconds << '\n';
    PrintMemoryPlan(engine.Value().MemoryPlan());
    if (before.available && afterLoad.available) {
        std::cout << "Process RSS before load MiB: " << MiB(before.residentBytes)
                  << '\n'
                  << "Process RSS after load MiB: "
                  << MiB(afterLoad.residentBytes) << '\n';
    } else {
        std::cout << "Process RSS: unavailable on this platform\n";
    }

    for (std::size_t run = 0U; run < options.warmup; ++run) {
        const auto result = engine.Value().Generate(
            options.prompt, BuildGenerationOptions(options, run));
        if (!result) {
            std::cerr << "Error: " << result.Error().ToString() << '\n';
            return 1;
        }
    }
    double totalMilliseconds = 0.0;
    std::size_t totalTokens = 0U;
    std::vector<double> latencies;
    for (std::size_t run = 0; run < options.runs; ++run) {
        const alaitake::GenerationOptions generation =
            BuildGenerationOptions(options, run);
        const auto start = std::chrono::steady_clock::now();
        alaitake::Result<alaitake::GenerationResult> result =
            engine.Value().Generate(options.prompt, generation);
        const auto end = std::chrono::steady_clock::now();
        if (!result) {
            std::cerr << "Error: " << result.Error().ToString() << "\n";
            return 1;
        }
        const double milliseconds =
            std::chrono::duration<double, std::milli>(end - start).count();
        const std::size_t tokens = result.Value().generatedTokenIds.size();
        totalMilliseconds += milliseconds;
        totalTokens += tokens;
        latencies.push_back(milliseconds);
        std::cout << "Run " << (run + 1U) << ": tokens=" << tokens
                  << " time_ms=" << milliseconds << " stop="
                  << alaitake::ToString(result.Value().stopReason)
                  << " forward_calls=" << result.Value().modelForwardCalls
                  << '\n';
    }
    const double averageMilliseconds =
        totalMilliseconds / static_cast<double>(options.runs);
    const double tokensPerSecond =
        totalMilliseconds > 0.0
            ? static_cast<double>(totalTokens) * 1000.0 / totalMilliseconds
            : 0.0;
    std::sort(latencies.begin(), latencies.end());
    const double median = (latencies[(latencies.size() - 1U) / 2U] +
                           latencies[latencies.size() / 2U]) / 2.0;
    // Nearest-rank 95th percentile, without multiplication overflow.
    const std::size_t p95Index = latencies.size() - 1U - latencies.size() / 20U;
    const alaitake::ProcessMemoryUsage afterRuns =
        alaitake::QueryProcessMemoryUsage();
    std::cout << "Average time ms: " << averageMilliseconds << '\n'
              << "Median time ms: " << median << '\n'
              << "P95 time ms: " << latencies[p95Index] << '\n'
              << "Total generated tokens: " << totalTokens << '\n'
              << "Throughput tokens/s: " << tokensPerSecond << '\n';
    if (afterRuns.available) {
        std::cout << "Process RSS after runs MiB: "
                  << MiB(afterRuns.residentBytes) << '\n'
                  << "Peak RSS MiB: " << MiB(afterRuns.peakResidentBytes)
                  << '\n';
    } else {
        std::cout << "Process RSS after runs: unavailable\n";
    }
    return 0;
}

int QuantizeStudyCommand(const CommandOptions& options) {
    const alaitake::RuntimeLimits limits = BuildLimits(options);
    alaitake::Result<alaitake::LoadedModel> originalLoaded =
        alaitake::RuntimeModelLoader::LoadCheckpoint(
            options.checkpointPath, limits);
    if (!originalLoaded) {
        std::cerr << "Error: " << originalLoaded.Error().ToString() << "\n";
        return 1;
    }
    alaitake::Result<alaitake::LoadedModel> quantizedLoaded =
        alaitake::RuntimeModelLoader::LoadCheckpoint(
            options.checkpointPath, limits);
    if (!quantizedLoaded) {
        std::cerr << "Error: " << quantizedLoaded.Error().ToString() << "\n";
        return 1;
    }

    const std::vector<const alaitake::Tensor*> originalParameters =
        originalLoaded.Value().model.ParameterTensors();
    std::vector<alaitake::Tensor*> quantizedParameters =
        quantizedLoaded.Value().model.MutableParameterTensors();
    if (originalParameters.size() != quantizedParameters.size()) {
        std::cerr << "Error: loaded model parameter collections do not match\n";
        return 1;
    }

    std::size_t matrixCount = 0U;
    std::size_t originalMatrixBytes = 0U;
    std::size_t quantizedMatrixBytes = 0U;
    std::size_t totalElements = 0U;
    double absoluteErrorSum = 0.0;
    double squaredErrorSum = 0.0;
    double squaredOriginalSum = 0.0;
    for (std::size_t index = 0U; index < originalParameters.size(); ++index) {
        const alaitake::Tensor& source = *originalParameters[index];
        if (source.Shape().Rank() != 2U) {
            continue;
        }
        alaitake::Result<alaitake::QuantizedMatrix> quantized =
            alaitake::QuantizeMatrixInt8PerRow(source);
        if (!quantized) {
            std::cerr << "Error: " << quantized.Error().ToString() << "\n";
            return 1;
        }
        alaitake::Result<alaitake::Tensor> reconstructed =
            alaitake::DequantizeMatrixInt8(quantized.Value());
        if (!reconstructed) {
            std::cerr << "Error: " << reconstructed.Error().ToString() << "\n";
            return 1;
        }
        const alaitake::Tensor& restored = reconstructed.Value();
        for (std::size_t element = 0U; element < source.NumElements();
             ++element) {
            const double originalValue =
                source.IsTyped<float>()
                    ? static_cast<double>(source.Data<float>()[element])
                    : source.Data<double>()[element];
            const double restoredValue =
                restored.IsTyped<float>()
                    ? static_cast<double>(restored.Data<float>()[element])
                    : restored.Data<double>()[element];
            const double difference = restoredValue - originalValue;
            absoluteErrorSum += std::fabs(difference);
            squaredErrorSum += difference * difference;
            squaredOriginalSum += originalValue * originalValue;
        }
        totalElements += source.NumElements();
        originalMatrixBytes +=
            source.NumElements() * alaitake::DataTypeSize(source.Type());
        quantizedMatrixBytes += quantized.Value().StorageBytes();
        ++matrixCount;
        *quantizedParameters[index] = std::move(reconstructed).Value();
    }

    if (matrixCount == 0U || totalElements == 0U) {
        std::cerr << "Error: checkpoint contains no rank-2 parameter matrices\n";
        return 1;
    }

    alaitake::Result<alaitake::Tokenizer> originalTokenizer =
        alaitake::RuntimeModelLoader::LoadTokenizer(
            options.tokenizerPath,
            originalLoaded.Value().info.configuration);
    if (!originalTokenizer) {
        std::cerr << "Error: " << originalTokenizer.Error().ToString() << "\n";
        return 1;
    }
    alaitake::Result<alaitake::Tokenizer> quantizedTokenizer =
        alaitake::RuntimeModelLoader::LoadTokenizer(
            options.tokenizerPath,
            quantizedLoaded.Value().info.configuration);
    if (!quantizedTokenizer) {
        std::cerr << "Error: " << quantizedTokenizer.Error().ToString() << "\n";
        return 1;
    }

    alaitake::Result<alaitake::InferenceEngine> originalEngine =
        alaitake::InferenceEngine::Create(
            std::move(originalLoaded).Value(),
            std::move(originalTokenizer).Value(), limits);
    if (!originalEngine) {
        std::cerr << "Error: " << originalEngine.Error().ToString() << "\n";
        return 1;
    }
    alaitake::Result<alaitake::InferenceEngine> quantizedEngine =
        alaitake::InferenceEngine::Create(
            std::move(quantizedLoaded).Value(),
            std::move(quantizedTokenizer).Value(), limits);
    if (!quantizedEngine) {
        std::cerr << "Error: " << quantizedEngine.Error().ToString() << "\n";
        return 1;
    }

    alaitake::Result<std::vector<alaitake::TokenId>> promptTokens =
        originalEngine.Value().Encode(options.prompt);
    if (!promptTokens) {
        std::cerr << "Error: " << promptTokens.Error().ToString() << "\n";
        return 1;
    }
    alaitake::Result<alaitake::Logits> originalLogits =
        originalEngine.Value().Forward(promptTokens.Value());
    if (!originalLogits) {
        std::cerr << "Error: " << originalLogits.Error().ToString() << "\n";
        return 1;
    }
    alaitake::Result<alaitake::Logits> quantizedLogits =
        quantizedEngine.Value().Forward(promptTokens.Value());
    if (!quantizedLogits) {
        std::cerr << "Error: " << quantizedLogits.Error().ToString() << "\n";
        return 1;
    }
    const alaitake::Tensor& originalValues = originalLogits.Value().Values();
    const alaitake::Tensor& quantizedValues = quantizedLogits.Value().Values();
    if (originalValues.NumElements() != quantizedValues.NumElements()) {
        std::cerr << "Error: logit tensors do not match\n";
        return 1;
    }
    double logitAbsoluteErrorSum = 0.0;
    double logitSquaredErrorSum = 0.0;
    double logitSquaredOriginalSum = 0.0;
    double logitMaximumError = 0.0;
    for (std::size_t index = 0U; index < originalValues.NumElements();
         ++index) {
        const double originalValue =
            originalValues.IsTyped<float>()
                ? static_cast<double>(originalValues.Data<float>()[index])
                : originalValues.Data<double>()[index];
        const double quantizedValue =
            quantizedValues.IsTyped<float>()
                ? static_cast<double>(quantizedValues.Data<float>()[index])
                : quantizedValues.Data<double>()[index];
        const double difference = quantizedValue - originalValue;
        const double absoluteDifference = std::fabs(difference);
        logitMaximumError =
            std::max(logitMaximumError, absoluteDifference);
        logitAbsoluteErrorSum += absoluteDifference;
        logitSquaredErrorSum += difference * difference;
        logitSquaredOriginalSum += originalValue * originalValue;
    }

    const alaitake::GenerationOptions generation =
        BuildGenerationOptions(options, 0U);
    alaitake::Result<alaitake::GenerationResult> originalGeneration =
        originalEngine.Value().GenerateTokens(promptTokens.Value(), generation);
    if (!originalGeneration) {
        std::cerr << "Error: " << originalGeneration.Error().ToString() << "\n";
        return 1;
    }
    alaitake::Result<alaitake::GenerationResult> quantizedGeneration =
        quantizedEngine.Value().GenerateTokens(promptTokens.Value(),
                                               generation);
    if (!quantizedGeneration) {
        std::cerr << "Error: " << quantizedGeneration.Error().ToString() << "\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(6)
              << "Int8 per-row symmetric weight quantization study\n"
              << "matrix_tensors=" << matrixCount << '\n'
              << "matrix_elements=" << totalElements << '\n'
              << "original_matrix_bytes=" << originalMatrixBytes << '\n'
              << "quantized_matrix_bytes=" << quantizedMatrixBytes << '\n'
              << "matrix_size_ratio="
              << (static_cast<double>(originalMatrixBytes) /
                  static_cast<double>(quantizedMatrixBytes))
              << '\n'
              << "weight_mean_absolute_error="
              << (absoluteErrorSum / static_cast<double>(totalElements))
              << '\n'
              << "weight_relative_frobenius_error="
              << std::sqrt(squaredErrorSum / squaredOriginalSum) << '\n'
              << "prompt_tokens=" << promptTokens.Value().size() << '\n'
              << "logit_max_absolute_difference=" << logitMaximumError << '\n'
              << "logit_mean_absolute_difference="
              << (logitAbsoluteErrorSum /
                  static_cast<double>(originalValues.NumElements()))
              << '\n'
              << "logit_relative_frobenius_difference="
              << std::sqrt(logitSquaredErrorSum / logitSquaredOriginalSum)
              << '\n'
              << "generated_token_count_original="
              << originalGeneration.Value().generatedTokenIds.size() << '\n'
              << "generated_token_count_quantized="
              << quantizedGeneration.Value().generatedTokenIds.size() << '\n'
              << "generated_tokens_match="
              << (originalGeneration.Value().generatedTokenIds ==
                          quantizedGeneration.Value().generatedTokenIds
                      ? "yes"
                      : "no")
              << '\n'
              << "original_generated_text:\n"
              << originalGeneration.Value().generatedText << '\n'
              << "quantized_generated_text:\n"
              << quantizedGeneration.Value().generatedText << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        PrintUsage(std::cerr);
        return 1;
    }
    const std::string command(argv[1]);
    if (command == "--help" || command == "-h") {
        PrintUsage(std::cout);
        return 0;
    }
    CommandOptions options;
    if (!ParseArguments(argc, argv, options)) {
        return 1;
    }
    if (command == "generate") {
        if (options.checkpointPath.empty() ||
            options.tokenizerPath.empty() || options.prompt.empty()) {
            std::cerr << "Error: generate requires --checkpoint, --tokenizer, "
                         "and --prompt\n";
            return 1;
        }
        return GenerateCommand(options);
    }
    if (command == "inspect") {
        if (options.checkpointPath.empty()) {
            std::cerr << "Error: inspect requires --checkpoint\n";
            return 1;
        }
        return InspectCommand(options);
    }
    if (command == "benchmark") {
        if (options.checkpointPath.empty() ||
            options.tokenizerPath.empty() || options.prompt.empty()) {
            std::cerr << "Error: benchmark requires --checkpoint, "
                         "--tokenizer, and --prompt\n";
            return 1;
        }
        return BenchmarkCommand(options);
    }
    if (command == "quantize-study") {
        if (options.checkpointPath.empty() ||
            options.tokenizerPath.empty() || options.prompt.empty()) {
            std::cerr << "Error: quantize-study requires --checkpoint, "
                         "--tokenizer, and --prompt\n";
            return 1;
        }
        return QuantizeStudyCommand(options);
    }
    if (command == "quantize-export") {
        if (options.checkpointPath.empty() || options.outputPath.empty()) {
            std::cerr << "Error: quantize-export requires --checkpoint and --output\n";
            return 1;
        }
        auto model = alaitake::RuntimeModelLoader::LoadCheckpoint(
            options.checkpointPath, BuildLimits(options));
        if (!model) {
            std::cerr << "Error: " << model.Error().ToString() << '\n';
            return 1;
        }
        const auto status = alaitake::SaveQuantizedModel(model.Value(), options.outputPath);
        if (!status) {
            std::cerr << "Error: " << status.ToString() << '\n';
            return 1;
        }
        std::cout << "Quantized model written to " << options.outputPath << '\n';
        return 0;
    }
    std::cerr << "Error: unknown command: " << command << "\n";
    PrintUsage(std::cerr);
    return 1;
}
