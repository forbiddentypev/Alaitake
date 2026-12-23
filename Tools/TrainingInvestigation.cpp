#include "Core/Numerical/TensorShape.h"
#include "Model/ModelFactory.h"
#include "Model/Inference/KeyValueCache.h"
#include "Model/Tokenization/Tokenizer.h"
#include "Training/Checkpoints/Checkpoint.h"
#include "Training/DataPipeline/TextDataset.h"
#include "Training/Gradients/GradientClipping.h"
#include "Training/Gradients/GradientCheck.h"
#include "Training/Optimization/LearningRateScheduler.h"
#include "Training/Pretraining/CrossEntropyLoss.h"
#include "Training/Pretraining/DifferentiableModel.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename T>
T Require(alaitake::Result<T> result) {
    if (!result) throw std::runtime_error(result.Error().ToString());
    return std::move(result).Value();
}

void Require(alaitake::Status status) {
    if (!status) throw std::runtime_error(status.ToString());
}

double Read(const alaitake::Tensor& tensor, std::size_t index) {
    return tensor.IsTyped<double>() ? tensor.Data<double>()[index]
                                    : static_cast<double>(tensor.Data<float>()[index]);
}

alaitake::Tensor Ids(std::size_t batch, std::size_t length,
                      const std::vector<std::int32_t>& ids) {
    auto tensor = Require(alaitake::Tensor::Zeros(alaitake::DataType::Int32,
        Require(alaitake::TensorShape::Create({batch, length}))));
    if (tensor.NumElements() != ids.size()) throw std::runtime_error("Invalid ID count");
    std::copy(ids.begin(), ids.end(), tensor.Data<std::int32_t>());
    return tensor;
}

// Independent scalar log-sum-exp implementation on the inference forward path.
double ReferenceLoss(const alaitake::AlaitakeModel& model,
                     const alaitake::Tensor& inputs, const alaitake::Tensor& targets) {
    const auto logits = Require(model.Forward(inputs));
    const auto& values = logits.Values();
    const auto vocabulary = model.Configuration().vocabularySize;
    double loss = 0.0;
    for (std::size_t row = 0; row < targets.NumElements(); ++row) {
        double maximum = -INFINITY;
        for (std::size_t v = 0; v < vocabulary; ++v)
            maximum = std::max(maximum, Read(values, row * vocabulary + v));
        double sum = 0.0;
        for (std::size_t v = 0; v < vocabulary; ++v)
            sum += std::exp(Read(values, row * vocabulary + v) - maximum);
        loss += std::log(sum) + maximum -
            Read(values, row * vocabulary + static_cast<std::size_t>(targets.Data<std::int32_t>()[row]));
    }
    return loss / static_cast<double>(targets.NumElements());
}

double Difference(const alaitake::Tensor& a, const alaitake::Tensor& b) {
    if (a.Type() != b.Type() || !(a.Shape() == b.Shape()))
        throw std::runtime_error("Tensor mismatch");
    double error = 0.0;
    for (std::size_t i = 0; i < a.NumElements(); ++i)
        error = std::max(error, std::abs(Read(a, i) - Read(b, i)));
    return error;
}

int ModelAudit(const std::string& checkpointPath) {
    if (std::filesystem::exists(checkpointPath))
        throw std::runtime_error("Round-trip output already exists; choose a new path");
    alaitake::ModelConfig config;
    config.vocabularySize = 11;
    config.embeddingDimension = 4;
    config.transformerLayers = 2;
    config.attentionHeadCount = 2;
    config.feedForwardDimension = 7;
    config.contextLength = 6;
    config.dataType = alaitake::DataType::Float64;
    config.initializationStandardDeviation = 0.15;
    auto model = Require(alaitake::ModelFactory::Create(config, 42));
    auto adapter = Require(alaitake::DifferentiableModel::Create(model));
    auto inputs = Ids(2, 4, {1, 2, 1, 3, 4, 1, 2, 5});
    auto targets = Ids(2, 4, {2, 1, 3, 4, 1, 2, 5, 6});
    auto native = Require(model.Forward(inputs));
    auto logits = Require(adapter.Forward(inputs));
    const double parity = Difference(native.Values(), logits.Value());
    auto loss = Require(alaitake::CrossEntropyLoss(logits, targets));
    const double referenceError = std::abs(Read(loss.Value(), 0) - ReferenceLoss(model, inputs, targets));
    Require(loss.Backward());

    auto parameters = model.MutableParameterTensors();
    std::vector<alaitake::Tensor> gradients;
    for (const auto& p : adapter.Parameters()) {
        if (!p.HasGradient()) throw std::runtime_error("Missing parameter gradient");
        gradients.push_back(p.Gradient());
    }
    Require(loss.Backward());
    double accumulationError = 0.0;
    for (std::size_t p = 0; p < gradients.size(); ++p) {
        const auto& accumulated = adapter.Parameters()[p].Gradient();
        for (std::size_t i = 0; i < accumulated.NumElements(); ++i)
            accumulationError = std::max(accumulationError,
                std::abs(Read(accumulated, i) - 2.0 * Read(gradients[p], i)));
    }
    std::cout << "forward_max_abs=" << parity << " loss_reference_abs=" << referenceError
              << " accumulation_max_abs=" << accumulationError << '\n';
    double maxError = 0.0;
    std::size_t checked = 0, failures = 0;
    for (std::size_t p = 0; p < parameters.size(); ++p) {
        auto& tensor = *parameters[p];
        auto* values = tensor.Data<double>();
        double localError = 0.0, norm = 0.0;
        for (std::size_t i = 0; i < tensor.NumElements(); ++i) {
            const double original = values[i], epsilon = 1e-5;
            values[i] = original + epsilon;
            const double plus = ReferenceLoss(model, inputs, targets);
            values[i] = original - epsilon;
            const double minus = ReferenceLoss(model, inputs, targets);
            values[i] = original;
            const double numerical = (plus - minus) / (2.0 * epsilon);
            const double analytic = Read(gradients[p], i);
            const double error = std::abs(numerical - analytic);
            localError = std::max(localError, error);
            norm += analytic * analytic;
            if (!std::isfinite(error) || error > 1e-6 + 1e-3 * std::max(std::abs(numerical), std::abs(analytic)))
                ++failures;
            ++checked;
        }
        maxError = std::max(maxError, localError);
        std::cout << "tensor=" << p << " elements=" << tensor.NumElements()
                  << " grad_norm=" << std::sqrt(norm) << " fd_max_abs=" << localError << '\n';
    }
    auto changed = Ids(2, 4, {1, 2, 1, 9, 4, 1, 2, 8});
    const auto changedLogits = Require(model.Forward(changed));
    double causalError = 0.0;
    for (std::size_t b = 0; b < 2; ++b)
        for (std::size_t t = 0; t < 3; ++t)
            for (std::size_t v = 0; v < config.vocabularySize; ++v) {
                const auto i = (b * 4 + t) * config.vocabularySize + v;
                causalError = std::max(causalError,
                    std::abs(Read(native.Values(), i) - Read(changedLogits.Values(), i)));
            }
    auto clip = Require(alaitake::ClipGradientsByGlobalNorm(adapter.Parameters(), 0.1));
    double clippedSquared = 0.0;
    for (const auto& p : adapter.Parameters())
        for (std::size_t i = 0; i < p.Gradient().NumElements(); ++i)
            clippedSquared += Read(p.Gradient(), i) * Read(p.Gradient(), i);
    alaitake::AdamWConfig optConfig;
    optConfig.learningRate = 1e-4;
    auto optimizer = Require(alaitake::AdamWOptimizer::Create(adapter.Parameters(), optConfig));
    const double before = ReferenceLoss(model, inputs, targets);
    std::vector<alaitake::Tensor> beforeParameters;
    for (const auto* p : parameters) beforeParameters.push_back(*p);
    Require(optimizer.Step());
    const double after = ReferenceLoss(model, inputs, targets);
    double updateError = 0.0;
    for (std::size_t p = 0; p < parameters.size(); ++p) {
        const auto& gradient = adapter.Parameters()[p].Gradient();
        for (std::size_t i = 0; i < gradient.NumElements(); ++i) {
            const double g = Read(gradient, i);
            const double expected = Read(beforeParameters[p], i) *
                (1.0 - optConfig.learningRate * optConfig.weightDecay) -
                optConfig.learningRate * g / (std::abs(g) + optConfig.epsilon);
            updateError = std::max(updateError, std::abs(Read(*parameters[p], i) - expected));
        }
    }
    alaitake::Checkpoint checkpoint;
    checkpoint.modelConfig = config;
    for (const auto* p : model.ParameterTensors()) checkpoint.parameters.push_back(*p);
    checkpoint.optimizerState = optimizer.State();
    checkpoint.globalStep = optimizer.StepCount();
    Require(checkpoint.Save(checkpointPath));
    auto loaded = Require(alaitake::Checkpoint::Load(checkpointPath));
    auto restored = Require(loaded.RestoreModel());
    double restoreError = 0.0;
    const auto originalParameters = model.ParameterTensors();
    const auto restoredParameters = restored.ParameterTensors();
    for (std::size_t p = 0; p < originalParameters.size(); ++p)
        restoreError = std::max(restoreError, Difference(*originalParameters[p], *restoredParameters[p]));
    auto originalOutput = Require(model.Forward(inputs));
    auto restoredOutput = Require(restored.Forward(inputs));
    auto restoredAdapter = Require(alaitake::DifferentiableModel::Create(restored));
    auto restoredOptimizer = Require(alaitake::AdamWOptimizer::Create(
        restoredAdapter.Parameters(), loaded.optimizerState.config));
    Require(restoredOptimizer.RestoreState(loaded.optimizerState));
    auto nextStep = [&](alaitake::DifferentiableModel& bound, alaitake::AdamWOptimizer& opt) {
        opt.ZeroGradients();
        auto nextLogits = Require(bound.Forward(inputs));
        auto nextLoss = Require(alaitake::CrossEntropyLoss(nextLogits, targets));
        Require(nextLoss.Backward());
        static_cast<void>(Require(alaitake::ClipGradientsByGlobalNorm(bound.Parameters(), 0.1)));
        Require(opt.Step());
    };
    nextStep(adapter, optimizer);
    nextStep(restoredAdapter, restoredOptimizer);
    double resumeError = 0.0;
    const auto resumedParameters = restored.ParameterTensors();
    for (std::size_t p = 0; p < parameters.size(); ++p)
        resumeError = std::max(resumeError, Difference(*parameters[p], *resumedParameters[p]));
    std::cout << "checked=" << checked << " fd_max_abs=" << maxError << " failures=" << failures
              << " causal_max_abs=" << causalError << '\n'
              << "clip_before=" << clip.totalNorm << " scale=" << clip.scale
              << " clip_after=" << std::sqrt(clippedSquared) << '\n'
              << "adam_loss_before=" << before << " after=" << after
              << " first_update_max_abs=" << updateError
              << " restore_parameter_max_abs=" << restoreError
              << " restore_logits_max_abs=" << Difference(originalOutput.Values(), restoredOutput.Values())
              << " restored_step=" << loaded.globalStep << " resumed_update_max_abs=" << resumeError << '\n';
    return failures == 0 && parity < 1e-10 && referenceError < 1e-10 &&
        accumulationError < 1e-10 && causalError < 1e-10 && restoreError == 0.0 &&
        updateError < 1e-10 && resumeError == 0.0 && after < before &&
        std::abs(std::sqrt(clippedSquared) - 0.1) < 1e-10 ? 0 : 1;
}

std::string Generate(const alaitake::AlaitakeModel& model,
                     const alaitake::Tokenizer& tokenizer, const std::string& prefix) {
    auto tokens = Require(tokenizer.Encode(prefix, {true, false, false}));
    std::vector<alaitake::TokenId> generated;
    for (std::size_t step = 0; step < 24; ++step) {
        std::vector<std::int32_t> input(tokens.begin(), tokens.end());
        auto output = Require(model.Forward(Ids(1, input.size(), input)));
        const auto& logits = output.Values();
        const auto vocabulary = model.Configuration().vocabularySize;
        const auto offset = (input.size() - 1) * vocabulary;
        std::size_t best = 0;
        for (std::size_t v = 1; v < vocabulary; ++v)
            if (Read(logits, offset + v) > Read(logits, offset + best)) best = v;
        if (best == static_cast<std::size_t>(alaitake::SpecialToken::Eos)) break;
        tokens.push_back(static_cast<alaitake::TokenId>(best));
        generated.push_back(static_cast<alaitake::TokenId>(best));
        if (tokens.size() >= model.Configuration().contextLength) break;
    }
    return Require(tokenizer.Decode(generated));
}

std::string Printable(const std::string& value) {
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    for (const char character : value) {
        const auto byte = static_cast<unsigned char>(character);
        if (byte >= 32 && byte <= 126 && byte != '\\') result.push_back(static_cast<char>(byte));
        else {
            result += "\\x";
            result.push_back(hex[byte >> 4U]);
            result.push_back(hex[byte & 15U]);
        }
    }
    return result;
}

int Overfit() {
    alaitake::TokenizerTrainingOptions options;
    options.vocabularySize = 260;
    auto tokenizer = Require(alaitake::Tokenizer::TrainByteLevelBpe("red sun rises.", options));
    auto encoded = Require(tokenizer.Encode("red sun rises.", {true, true, false}));
    std::vector<std::int32_t> input(encoded.begin(), encoded.end() - 1);
    std::vector<std::int32_t> target(encoded.begin() + 1, encoded.end());
    auto inputs = Ids(1, input.size(), input);
    auto targets = Ids(1, target.size(), target);
    alaitake::ModelConfig config;
    config.vocabularySize = tokenizer.GetVocabulary().Size();
    config.embeddingDimension = 16;
    config.transformerLayers = 1;
    config.attentionHeadCount = 2;
    config.feedForwardDimension = 32;
    config.contextLength = 32;
    for (std::uint64_t seed : {1ULL, 2ULL, 3ULL}) {
        auto model = Require(alaitake::ModelFactory::Create(config, seed));
        auto adapter = Require(alaitake::DifferentiableModel::Create(model));
        alaitake::AdamWConfig optConfig;
        optConfig.learningRate = 0.01;
        optConfig.weightDecay = 0.0;
        auto optimizer = Require(alaitake::AdamWOptimizer::Create(adapter.Parameters(), optConfig));
        double previousLoss = std::numeric_limits<double>::infinity();
        std::size_t increases = 0;
        for (std::size_t step = 0; step <= 200; ++step) {
            if (step == 0 || step == 1 || step == 10 || step == 40 || step == 100 || step == 200)
                std::cout << "seed=" << seed << " step=" << step
                          << " loss=" << ReferenceLoss(model, inputs, targets)
                          << " continuation=[" << Printable(Generate(model, tokenizer, "red ")) << "]\n";
            if (step == 200) break;
            optimizer.ZeroGradients();
            auto logits = Require(adapter.Forward(inputs));
            auto loss = Require(alaitake::CrossEntropyLoss(logits, targets));
            const double currentLoss = Read(loss.Value(), 0);
            if (currentLoss > previousLoss + 1e-6) ++increases;
            previousLoss = currentLoss;
            Require(loss.Backward());
            static_cast<void>(Require(alaitake::ClipGradientsByGlobalNorm(adapter.Parameters(), 1.0)));
            Require(optimizer.Step());
        }
        std::cout << "seed=" << seed << " loss_increases=" << increases << '\n';
        if (Generate(model, tokenizer, "red ") != "sun rises.")
            throw std::runtime_error("Overfit continuation did not match");
    }
    return 0;
}

int ContextOverfit() {
    alaitake::TokenizerTrainingOptions options;
    options.vocabularySize = 260;
    auto tokenizer = Require(alaitake::Tokenizer::TrainByteLevelBpe("red sun. tan mud.", options));
    const auto a = Require(tokenizer.Encode("red sun.", {true, true, false}));
    const auto b = Require(tokenizer.Encode("tan mud.", {true, true, false}));
    if (a.size() != b.size()) throw std::runtime_error("Sequences must have equal lengths");
    const std::size_t length = a.size() - 1;
    std::vector<std::int32_t> input, target;
    for (const auto& sequence : {a, b}) {
        input.insert(input.end(), sequence.begin(), sequence.end() - 1);
        target.insert(target.end(), sequence.begin() + 1, sequence.end());
    }
    auto inputs = Ids(2, length, input);
    auto targets = Ids(2, length, target);
    alaitake::ModelConfig config;
    config.vocabularySize = tokenizer.GetVocabulary().Size();
    config.embeddingDimension = 16;
    config.transformerLayers = 1;
    config.attentionHeadCount = 2;
    config.feedForwardDimension = 32;
    config.contextLength = 32;
    for (std::uint64_t seed : {1ULL, 2ULL, 3ULL}) {
        auto model = Require(alaitake::ModelFactory::Create(config, seed));
        auto bound = Require(alaitake::DifferentiableModel::Create(model));
        alaitake::AdamWConfig optionsAdam;
        optionsAdam.learningRate = 0.01;
        optionsAdam.weightDecay = 0.0;
        auto optimizer = Require(alaitake::AdamWOptimizer::Create(bound.Parameters(), optionsAdam));
        for (std::size_t step = 0; step < 200; ++step) {
            optimizer.ZeroGradients();
            auto logits = Require(bound.Forward(inputs));
            auto loss = Require(alaitake::CrossEntropyLoss(logits, targets));
            Require(loss.Backward());
            static_cast<void>(Require(alaitake::ClipGradientsByGlobalNorm(bound.Parameters(), 1.0)));
            Require(optimizer.Step());
        }
        const auto red = Generate(model, tokenizer, "red ");
        const auto tan = Generate(model, tokenizer, "tan ");
        std::cout << "seed=" << seed << " loss=" << ReferenceLoss(model, inputs, targets)
                  << " red=[" << Printable(red) << "] tan=[" << Printable(tan) << "]\n";
        if (red != "sun." || tan != "mud.") throw std::runtime_error("Context overfit did not converge");
    }
    return 0;
}

int Corpus(const std::string& path, const std::string& tokenizerPath, bool tsv) {
    auto tokenizer = Require(alaitake::Tokenizer::Load(tokenizerPath));
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open corpus");
    std::map<std::string, std::size_t> lines;
    std::map<alaitake::TokenId, std::size_t> frequencies;
    std::set<std::vector<alaitake::TokenId>> distinct;
    std::size_t bytes = 0, tokens = 0, unknown = 0, records = 0;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || (tsv && line.front() == '#')) continue;
        std::string text = line;
        if (tsv) {
            const auto first = line.find('\t');
            const auto second = line.find('\t', first + 1);
            if (first == std::string::npos || second == std::string::npos)
                throw std::runtime_error("Invalid TSV");
            const auto third = line.find('\t', second + 1);
            text = "User: " + line.substr(first + 1, second - first - 1) +
                "\nAssistant: " + line.substr(second + 1, third == std::string::npos ? third : third - second - 1);
        }
        ++lines[text];
        auto ids = Require(tokenizer.Encode(text));
        if (Require(tokenizer.Decode(ids)) != text) throw std::runtime_error("Round-trip failed");
        distinct.insert(ids);
        bytes += text.size();
        tokens += ids.size();
        ++records;
        for (auto id : ids) {
            ++frequencies[id];
            if (id == static_cast<alaitake::TokenId>(alaitake::SpecialToken::Unk)) ++unknown;
        }
    }
    std::size_t duplicates = 0;
    for (const auto& [lineText, count] : lines) {
        static_cast<void>(lineText);
        if (count > 1) duplicates += count - 1;
    }
    std::cout << "records=" << records << " unique_lines=" << lines.size()
              << " duplicate_lines=" << duplicates << " unique_token_sequences=" << distinct.size()
              << " bytes=" << bytes << " tokens=" << tokens << " unknown=" << unknown
              << " bytes_per_token=" << (tokens ? static_cast<double>(bytes) / static_cast<double>(tokens) : 0.0)
              << " used_tokens=" << frequencies.size() << "/" << tokenizer.GetVocabulary().Size() << '\n';
    std::vector<std::pair<std::size_t, alaitake::TokenId>> ranked;
    for (const auto& [id, count] : frequencies) ranked.emplace_back(count, id);
    std::sort(ranked.rbegin(), ranked.rend());
    for (std::size_t i = 0; i < std::min<std::size_t>(12, ranked.size()); ++i) {
        const auto [count, id] = ranked[i];
        std::cout << "token_id=" << id << " count=" << count << " text="
                  << Require(tokenizer.Decode({id}, {true})) << '\n';
    }
    return file.bad() ? 1 : 0;
}

using Grams = std::set<std::vector<alaitake::TokenId>>;

void AddGrams(Grams& grams, const std::vector<alaitake::TokenId>& tokens,
              std::size_t width) {
    for (std::size_t i = 0; i + width <= tokens.size(); ++i)
        grams.emplace(tokens.begin() + static_cast<std::ptrdiff_t>(i),
                      tokens.begin() + static_cast<std::ptrdiff_t>(i + width));
}

void GramOverlap(const Grams& training, const std::vector<alaitake::TokenId>& tokens,
                 std::size_t width) {
    std::size_t matching = 0;
    const std::size_t total = tokens.size() >= width ? tokens.size() - width + 1 : 0;
    for (std::size_t i = 0; i < total; ++i) {
        const std::vector<alaitake::TokenId> gram(
            tokens.begin() + static_cast<std::ptrdiff_t>(i),
            tokens.begin() + static_cast<std::ptrdiff_t>(i + width));
        if (training.contains(gram)) ++matching;
    }
    std::cout << "gram" << width << "_seen=" << matching << "/" << total << ' ';
}

int StreamAudit(const std::string& path, const std::string& tokenizerPath) {
    auto tokenizer = Require(alaitake::Tokenizer::Load(tokenizerPath));
    auto dataset = Require(alaitake::TextDataset::Load(path,
        {"Investigation", "Existing experiment corpus", "CC0-1.0", "1", ""}));
    std::vector<alaitake::TokenId> stream;
    for (const auto& document : dataset.Documents()) {
        const auto tokens = Require(tokenizer.Encode(document));
        stream.insert(stream.end(), tokens.begin(), tokens.end());
    }
    if (stream.size() <= 33) throw std::runtime_error("Stream is too short for a split");
    const auto split = stream.size() - std::max<std::size_t>(
        33, static_cast<std::size_t>(static_cast<double>(stream.size()) * 0.1));
    std::vector<alaitake::TokenId> train(stream.begin(), stream.begin() + static_cast<std::ptrdiff_t>(split));
    std::vector<alaitake::TokenId> validation(stream.begin() + static_cast<std::ptrdiff_t>(split), stream.end());
    std::cout << "train_tokens=" << train.size() << " validation_tokens=" << validation.size() << ' ';
    std::map<alaitake::TokenId, std::size_t> frequencies;
    for (auto id : train) ++frequencies[id];
    double entropy = 0.0;
    for (const auto& [id, count] : frequencies) {
        static_cast<void>(id);
        const double p = static_cast<double>(count) / static_cast<double>(train.size());
        entropy -= p * std::log2(p);
    }
    std::size_t unseen = 0;
    for (auto id : validation) if (!frequencies.contains(id)) ++unseen;
    std::cout << "train_distinct=" << frequencies.size() << " entropy_bits=" << entropy
              << " validation_unseen=" << unseen << ' ';
    for (const std::size_t width : {4U, 8U}) {
        Grams grams;
        AddGrams(grams, train, width);
        GramOverlap(grams, validation, width);
    }
    std::cout << '\n';
    return 0;
}

struct Row {
    std::string prompt, response;
};

std::vector<Row> ReadRows(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open TSV");
    std::vector<Row> rows;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.front() == '#') continue;
        const auto first = line.find('\t');
        const auto second = first == std::string::npos ? first : line.find('\t', first + 1);
        const auto third = second == std::string::npos ? second : line.find('\t', second + 1);
        if (second == std::string::npos) throw std::runtime_error("Invalid TSV");
        rows.push_back({line.substr(first + 1, second - first - 1),
                        line.substr(second + 1, third == std::string::npos ? third : third - second - 1)});
    }
    if (file.bad()) throw std::runtime_error("Cannot read TSV");
    return rows;
}

int SplitAudit(const std::string& trainingPath, const std::string& evaluationPath,
               const std::string& tokenizerPath) {
    auto tokenizer = Require(alaitake::Tokenizer::Load(tokenizerPath));
    const auto training = ReadRows(trainingPath);
    const auto evaluation = ReadRows(evaluationPath);
    std::set<std::string> prompts, responses;
    Grams four, eight;
    for (const auto& row : training) {
        prompts.insert(row.prompt);
        responses.insert(row.response);
        const auto tokens = Require(tokenizer.Encode(row.prompt));
        AddGrams(four, tokens, 4);
        AddGrams(eight, tokens, 8);
    }
    std::size_t samePrompt = 0, sameResponse = 0;
    // Measure n-grams per prompt, without crossing record boundaries.
    std::size_t seen4 = 0, total4 = 0, seen8 = 0, total8 = 0;
    for (const auto& row : evaluation) {
        samePrompt += prompts.contains(row.prompt) ? 1U : 0U;
        sameResponse += responses.contains(row.response) ? 1U : 0U;
        const auto tokens = Require(tokenizer.Encode(row.prompt));
        for (const std::size_t width : {4U, 8U}) {
            const auto& grams = width == 4 ? four : eight;
            auto& seen = width == 4 ? seen4 : seen8;
            auto& total = width == 4 ? total4 : total8;
            for (std::size_t i = 0; i + width <= tokens.size(); ++i) {
                ++total;
                if (grams.contains({tokens.begin() + static_cast<std::ptrdiff_t>(i),
                                    tokens.begin() + static_cast<std::ptrdiff_t>(i + width)})) ++seen;
            }
        }
    }
    std::cout << "evaluation_rows=" << evaluation.size() << " exact_prompts=" << samePrompt
              << " exact_responses=" << sameResponse << " prompt_gram4_seen=" << seen4 << "/" << total4
              << " prompt_gram8_seen=" << seen8 << "/" << total8 << '\n';
    return 0;
}

int TokenProbe(const std::string& tokenizerPath) {
    auto tokenizer = Require(alaitake::Tokenizer::Load(tokenizerPath));
    std::string bytes;
    for (unsigned int i = 0; i < 256; ++i) bytes.push_back(static_cast<char>(i));
    const auto encoded = Require(tokenizer.Encode(bytes));
    if (Require(tokenizer.Decode(encoded)) != bytes) throw std::runtime_error("Byte round-trip failed");
    std::cout << "all_bytes_roundtrip=1 tokens=" << encoded.size() << '\n';
    const std::string special = "<bos>hi<eos>";
    for (const bool parse : {false, true}) {
        const auto ids = Require(tokenizer.Encode(special, {false, false, parse}));
        std::cout << "parse_special=" << parse << " tokens=" << ids.size()
                  << " decoded_with_special=[" << Require(tokenizer.Decode(ids, {true}))
                  << "] decoded_default=[" << Require(tokenizer.Decode(ids)) << "]\n";
    }
    const auto invalid = tokenizer.Decode({alaitake::InvalidTokenId});
    std::cout << "invalid_id_rejected=" << !invalid << '\n';
    auto sparseVocabulary = Require(alaitake::Vocabulary::Create());
    auto sparse = Require(alaitake::Tokenizer::CreateByteLevelBpe(std::move(sparseVocabulary)));
    const auto missing = Require(sparse.Encode("a"));
    std::cout << "sparse_vocabulary_unknown="
              << (missing.size() == 1 && missing[0] == static_cast<alaitake::TokenId>(alaitake::SpecialToken::Unk))
              << " default_decoded_size=" << Require(sparse.Decode(missing)).size() << '\n';
    for (const std::string sample : {"Alaitake predicts the next token.", "Translate water to Spanish.",
             "La rivière traverse le village.", "El árbol crece junto al río.",
             "The compiler returned an integer.", "你好世界"}) {
        const auto ids = Require(tokenizer.Encode(sample));
        std::cout << "sample=[" << sample << "] bytes=" << sample.size() << " tokens=" << ids.size()
                  << " ids=";
        for (auto id : ids) std::cout << id << ',';
        std::cout << " roundtrip=" << (Require(tokenizer.Decode(ids)) == sample) << '\n';
    }
    return 0;
}

int Numerics() {
    auto logits = Require(alaitake::Tensor::Zeros(alaitake::DataType::Float64,
        Require(alaitake::TensorShape::Create({1, 1, 3}))));
    auto* values = logits.Data<double>();
    values[0] = -1000; values[1] = 0; values[2] = 1000;
    auto variable = Require(alaitake::CreateParameter(logits));
    auto targets = Ids(1, 1, {0});
    auto loss = Require(alaitake::CrossEntropyLoss(variable, targets));
    Require(loss.Backward());
    const auto* gradient = variable.Gradient().Data<double>();
    std::cout << "large_logits_loss=" << Read(loss.Value(), 0) << " gradient="
              << gradient[0] << "," << gradient[1] << "," << gradient[2] << '\n';
    auto shifted = logits;
    std::fill_n(shifted.Data<double>(), 3, 1e20);
    auto shiftedVariable = Require(alaitake::CreateParameter(shifted));
    auto shiftedLoss = Require(alaitake::CrossEntropyLoss(shiftedVariable, targets));
    std::cout << "equal_large_logits_loss=" << Read(shiftedLoss.Value(), 0)
              << " expected=" << std::log(3.0) << '\n';
    auto nanGradient = Require(alaitake::Tensor::Zeros(alaitake::DataType::Float64,
        Require(alaitake::TensorShape::Create({1, 1, 3}))));
    nanGradient.Data<double>()[0] = std::numeric_limits<double>::quiet_NaN();
    variable.ZeroGradient();
    Require(variable.AccumulateGradient(nanGradient));
    const auto clip = Require(alaitake::ClipGradientsByGlobalNorm({variable}, 1.0));
    auto optimizer = Require(alaitake::AdamWOptimizer::Create({variable}, {}));
    Require(optimizer.Step());
    std::cout << "nan_clip_norm_finite=" << std::isfinite(clip.totalNorm)
              << " nan_optimizer_parameter_finite=" << std::isfinite(Read(variable.Value(), 0)) << '\n';
    auto scalar = Require(alaitake::Tensor::Zeros(alaitake::DataType::Float64,
        Require(alaitake::TensorShape::Create({}))));
    auto parameter = Require(alaitake::CreateParameter(scalar));
    const auto check = Require(alaitake::CheckGradients({parameter},
        [](const std::vector<alaitake::Variable>& parameters) {
            return alaitake::Scale(parameters[0], std::numeric_limits<double>::quiet_NaN());
        }));
    std::cout << "nan_gradient_check_passed=" << check.passed
              << " reported_max_absolute_error=" << check.maximumAbsoluteError << '\n';
    alaitake::LearningRateScheduleConfig config;
    config.initialLearningRate = 0.003;
    config.minimumLearningRate = 0.0003;
    config.warmupSteps = 100;
    config.totalSteps = 1200;
    const auto schedule = Require(alaitake::LearningRateScheduler::Create(config));
    for (const auto step : {0U, 99U, 100U, 650U, 1199U, 1200U})
        std::cout << "schedule_step=" << step << " lr=" << schedule.LearningRateAt(step) << '\n';
    return 0;
}

int Profile(const std::string& checkpointPath) {
    auto checkpoint = Require(alaitake::Checkpoint::Load(checkpointPath));
    auto model = Require(checkpoint.RestoreModel());
    auto bound = Require(alaitake::DifferentiableModel::Create(model));
    const auto& config = model.Configuration();
    const std::size_t length = std::min<std::size_t>(32, config.contextLength);
    if (length < 2 || config.vocabularySize < 6) throw std::runtime_error("Model too small");
    std::vector<std::int32_t> values(4 * length), targetValues(4 * length);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<std::int32_t>(4 + (i * 7 + 3) % (config.vocabularySize - 4));
        targetValues[i] = static_cast<std::int32_t>(4 + ((i + 1) * 7 + 3) % (config.vocabularySize - 4));
    }
    auto inputs = Ids(4, length, values);
    auto targets = Ids(4, length, targetValues);
    auto native = Require(model.Forward(inputs));
    auto differentiable = Require(bound.Forward(inputs));
    const double parity = Difference(native.Values(), differentiable.Value());
    std::vector<std::int32_t> single(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(length));
    auto full = Require(model.Forward(Ids(1, length, single)));
    auto cache = Require(alaitake::KeyValueCache::Create(config));
    const std::size_t prefix = length / 2;
    auto first = Require(model.ForwardWithCache(Ids(1, prefix,
        {single.begin(), single.begin() + static_cast<std::ptrdiff_t>(prefix)}), cache));
    auto second = Require(model.ForwardWithCache(Ids(1, length - prefix,
        {single.begin() + static_cast<std::ptrdiff_t>(prefix), single.end()}), cache));
    double cacheError = 0.0;
    for (std::size_t t = 0; t < length; ++t)
        for (std::size_t v = 0; v < config.vocabularySize; ++v) {
            const auto& chunk = t < prefix ? first.Values() : second.Values();
            const auto index = (t < prefix ? t : t - prefix) * config.vocabularySize + v;
            cacheError = std::max(cacheError, std::abs(Read(full.Values(), t * config.vocabularySize + v) -
                                                       Read(chunk, index)));
        }
    auto optimizer = Require(alaitake::AdamWOptimizer::Create(bound.Parameters(), {}));
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t step = 0; step < 3; ++step) {
        optimizer.ZeroGradients();
        auto logits = Require(bound.Forward(inputs));
        auto loss = Require(alaitake::CrossEntropyLoss(logits, targets));
        Require(loss.Backward());
        static_cast<void>(Require(alaitake::ClipGradientsByGlobalNorm(bound.Parameters(), 1.0)));
        Require(optimizer.Step());
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "parameters=" << model.ParameterCount() << " batch=4 sequence=" << length
              << " float_forward_max_abs=" << parity << " cache_max_abs=" << cacheError
              << " steps=3 seconds=" << seconds << " targets_per_second="
              << static_cast<double>(3 * 4 * length) / seconds << '\n';
    return parity < 1e-4 && cacheError < 1e-4 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::cout << std::setprecision(12);
    try {
        if (argc == 3 && std::string(argv[1]) == "model") return ModelAudit(argv[2]);
        if (argc == 2 && std::string(argv[1]) == "overfit") return Overfit();
        if (argc == 2 && std::string(argv[1]) == "context") return ContextOverfit();
        if (argc == 2 && std::string(argv[1]) == "numerics") return Numerics();
        if (argc == 3 && std::string(argv[1]) == "profile") return Profile(argv[2]);
        if (argc == 3 && std::string(argv[1]) == "tokens") return TokenProbe(argv[2]);
        if (argc == 4 && std::string(argv[1]) == "stream") return StreamAudit(argv[2], argv[3]);
        if (argc == 5 && std::string(argv[1]) == "split") return SplitAudit(argv[2], argv[3], argv[4]);
        if (argc == 4 && (std::string(argv[1]) == "text" || std::string(argv[1]) == "tsv"))
            return Corpus(argv[2], argv[3], std::string(argv[1]) == "tsv");
        std::cerr << "Usage: TrainingInvestigation model NEW_CHECKPOINT | overfit | context | numerics | profile CHECKPOINT | tokens TOKENIZER | "
                     "stream FILE TOKENIZER | split TRAIN EVAL TOKENIZER | text FILE TOKENIZER | tsv FILE TOKENIZER\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
