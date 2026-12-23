#include "Model/Tokenization/Tokenizer.h"
#include "Runtime/Inference/InferenceEngine.h"
#include "Training/Checkpoints/Checkpoint.h"
#include "Training/InstructionTuning/InstructionTrainer.h"
#include "Alaitake/API/Runtime.h"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>

namespace {

struct Options {
    std::string command, checkpoint, tokenizer, train, validation, data, output;
    std::size_t steps = 500, batchSize = 4, maxNewTokens = 24;
    std::uint64_t seed = 20261223;
    double learningRate = 0.0005;
};

template <typename T>
bool Number(std::string_view text, T& result) {
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
    return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
}

bool Parse(int argc, char** argv, Options& options) {
    if (argc < 2) return false;
    options.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string flag = argv[i];
        if (++i >= argc) return false;
        const std::string value = argv[i];
        if (flag == "--checkpoint") options.checkpoint = value;
        else if (flag == "--tokenizer") options.tokenizer = value;
        else if (flag == "--train") options.train = value;
        else if (flag == "--validation") options.validation = value;
        else if (flag == "--data") options.data = value;
        else if (flag == "--output") options.output = value;
        else if (flag == "--steps" && Number(value, options.steps)) {}
        else if (flag == "--batch-size" && Number(value, options.batchSize)) {}
        else if (flag == "--seed" && Number(value, options.seed)) {}
        else if (flag == "--learning-rate" && Number(value, options.learningRate)) {}
        else if (flag == "--max-new-tokens" && Number(value, options.maxNewTokens)) {}
        else return false;
    }
    return !options.checkpoint.empty() && !options.tokenizer.empty() &&
        ((options.command == "train" && !options.train.empty() &&
          !options.validation.empty() && !options.output.empty()) ||
         (options.command == "benchmark" && !options.data.empty())) &&
        options.steps > 0 && options.batchSize > 0 && options.maxNewTokens > 0 &&
        std::isfinite(options.learningRate) && options.learningRate > 0;
}

std::string Trim(std::string text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1U);
}

int Fail(const alaitake::Status& status) {
    std::cerr << status.ToString() << '\n';
    return 1;
}

void PrintEvaluation(std::string_view name, const alaitake::InstructionEvaluation& evaluation) {
    std::cout << name << "_loss=" << evaluation.loss << '\n'
              << name << "_token_accuracy=" << evaluation.tokenAccuracy << '\n'
              << name << "_target_tokens=" << evaluation.targetTokens << '\n';
}

int Train(const Options& options) {
    auto checkpoint = alaitake::Checkpoint::Load(options.checkpoint);
    if (!checkpoint) return Fail(checkpoint.Error());
    auto model = checkpoint.Value().RestoreModel();
    if (!model) return Fail(model.Error());
    auto tokenizer = alaitake::Tokenizer::Load(options.tokenizer);
    if (!tokenizer) return Fail(tokenizer.Error());
    const auto& config = model.Value().Configuration();
    if (tokenizer.Value().GetVocabulary().Size() != config.vocabularySize) {
        std::cerr << "Tokenizer vocabulary does not match checkpoint\n";
        return 1;
    }
    auto train = alaitake::InstructionDataset::Load(options.train, tokenizer.Value(), config.contextLength);
    auto validation = alaitake::InstructionDataset::Load(options.validation, tokenizer.Value(), config.contextLength);
    if (!train) return Fail(train.Error());
    if (!validation) return Fail(validation.Error());
    std::set<std::string> prompts;
    for (std::size_t i = 0; i < train.Value().Size(); ++i) prompts.insert(train.Value().Example(i).prompt);
    for (std::size_t i = 0; i < validation.Value().Size(); ++i) {
        if (prompts.contains(validation.Value().Example(i).prompt)) {
            std::cerr << "Training and validation prompts overlap\n";
            return 1;
        }
    }
    auto initial = alaitake::EvaluateInstructions(model.Value(), validation.Value(), options.batchSize);
    if (!initial) return Fail(initial.Error());
    std::cout << std::setprecision(10);
    PrintEvaluation("initial_validation", initial.Value());
    alaitake::TrainingConfig training;
    training.totalSteps = options.steps;
    training.optimizer.learningRate = options.learningRate;
    training.schedule.initialLearningRate = options.learningRate;
    training.schedule.minimumLearningRate = options.learningRate * 0.1;
    training.schedule.totalSteps = options.steps;
    auto result = alaitake::TrainInstructions(model.Value(), train.Value(), training,
        options.batchSize, options.seed, [](const alaitake::TrainingStepMetrics& metrics) {
            if (metrics.step == 1 || metrics.step % 100 == 0)
                std::cout << "step=" << metrics.step << " loss=" << metrics.loss
                          << " gradient_norm=" << metrics.gradientNorm << std::endl;
        });
    if (!result) return Fail(result.Error());
    auto final = alaitake::EvaluateInstructions(model.Value(), validation.Value(), options.batchSize);
    if (!final) return Fail(final.Error());
    PrintEvaluation("final_validation", final.Value());
    alaitake::Checkpoint saved;
    saved.modelConfig = config;
    for (const auto* tensor : model.Value().ParameterTensors()) saved.parameters.push_back(*tensor);
    saved.optimizerState = std::move(result.Value().optimizerState);
    saved.globalStep = result.Value().steps;
    const auto status = saved.Save(options.output);
    if (!status) return Fail(status);
    std::cout << "saved=" << options.output << '\n';
    return 0;
}

int Benchmark(const Options& options) {
    namespace api = alaitake::api;
    auto engine = api::Runtime::Create();
    if (!engine) { std::cerr << engine.GetError().ToString() << '\n'; return 1; }
    api::ModelLoadRequest load;
    load.checkpointPath = options.checkpoint;
    load.tokenizerPath = options.tokenizer;
    const auto loaded = engine.Value().LoadModel(load);
    if (!loaded) { std::cerr << loaded.ToString() << '\n'; return 1; }
    const auto info = engine.Value().GetModelInfo();
    if (!info) { std::cerr << info.GetError().ToString() << '\n'; return 1; }
    auto tokenizer = alaitake::Tokenizer::Load(options.tokenizer);
    if (!tokenizer) return Fail(tokenizer.Error());
    auto data = alaitake::InstructionDataset::Load(options.data, tokenizer.Value(),
                                                   info.Value().contextLength);
    if (!data) return Fail(data.Error());
    std::map<std::string, std::pair<std::size_t, std::size_t>> counts;
    std::size_t correct = 0;
    for (std::size_t i = 0; i < data.Value().Size(); ++i) {
        const auto& example = data.Value().Example(i);
        api::ChatCompletionRequest request;
        request.parameters.maxNewTokens = options.maxNewTokens;
        std::size_t start = 0;
        while (start < example.history.size()) {
            const auto end = example.history.find('\n', start);
            const auto line = example.history.substr(start, end == std::string::npos ? end : end - start);
            const bool user = line.starts_with("User: ");
            request.messages.push_back({user ? api::ChatRole::User : api::ChatRole::Assistant,
                                        line.substr(user ? 6U : 11U)});
            if (end == std::string::npos) break;
            start = end + 1U;
        }
        request.messages.push_back({api::ChatRole::User, example.prompt});
        auto output = engine.Value().ChatCompletions(request);
        if (!output) { std::cerr << output.GetError().ToString() << '\n'; return 1; }
        const bool match = Trim(output.Value().content) == Trim(example.response);
        auto& category = counts[example.category];
        ++category.second;
        if (match) { ++category.first; ++correct; }
        std::cout << "category=" << example.category << " match=" << (match ? 1 : 0)
                  << " prompt=[" << example.prompt << "] expected=[" << example.response
                  << "] actual=[" << Trim(output.Value().content) << "]\n";
    }
    for (const auto& [name, count] : counts)
        std::cout << "category=" << name << " correct=" << count.first << " total=" << count.second << '\n';
    std::cout << "correct=" << correct << " total=" << data.Value().Size()
              << " exact_match=" << static_cast<double>(correct) / static_cast<double>(data.Value().Size()) << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!Parse(argc, argv, options)) {
        std::cerr << "Usage:\n"
                     "  InstructionTool train --checkpoint FILE --tokenizer FILE --train TSV --validation TSV --output FILE"
                     " [--steps N --batch-size N --seed N --learning-rate X]\n"
                     "  InstructionTool benchmark --checkpoint FILE --tokenizer FILE --data TSV [--max-new-tokens N]\n";
        return 2;
    }
    return options.command == "train" ? Train(options) : Benchmark(options);
}
