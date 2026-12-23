#include "Training/InstructionTuning/InstructionDataset.h"

#include "Core/Numerical/TensorShape.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <set>
#include <string_view>
#include <utility>

namespace alaitake {
namespace {

Status Invalid(std::string message) {
    return Status::Failure(ErrorCode::InvalidArgument, std::move(message));
}

bool ValidHistory(const std::string& history) {
    if (history.empty()) return true;
    std::size_t start = 0;
    bool user = true;
    while (start < history.size()) {
        const auto end = history.find('\n', start);
        const auto line = history.substr(start, end == std::string::npos ? end : end - start);
        const std::string_view prefix = user ? "User: " : "Assistant: ";
        if (!line.starts_with(prefix) || line.size() == prefix.size()) return false;
        user = !user;
        if (end == std::string::npos) break;
        start = end + 1U;
        if (start == history.size()) return false;
    }
    return user;
}

std::string DecodeHistory(std::string text) {
    std::size_t offset = 0;
    while ((offset = text.find("\\n", offset)) != std::string::npos) {
        text.replace(offset, 2, "\n");
        ++offset;
    }
    return text;
}

}  // namespace

InstructionDataset::InstructionDataset(
    std::vector<InstructionExample> examples, std::vector<EncodedExample> encoded)
    : mExamples(std::move(examples)), mEncoded(std::move(encoded)) {}

std::string InstructionDataset::FormatPrompt(const std::string& prompt) {
    return "User: " + prompt + "\nAssistant:";
}

std::string InstructionDataset::FormatPrompt(const InstructionExample& example) {
    return (example.history.empty() ? "" : example.history + "\n") + FormatPrompt(example.prompt);
}

Result<InstructionDataset> InstructionDataset::Load(
    const std::string& path, const Tokenizer& tokenizer, std::size_t contextLength) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return Result<InstructionDataset>::Failure(
        Status::Failure(ErrorCode::IoFailure, "Cannot open instruction dataset: " + path));
    std::vector<InstructionExample> examples;
    std::string line;
    std::size_t lineNumber = 0;
    while (std::getline(file, line)) {
        ++lineNumber;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.front() == '#') continue;
        const auto first = line.find('\t');
        const auto second = first == std::string::npos ? first : line.find('\t', first + 1U);
        const auto third = second == std::string::npos ? second : line.find('\t', second + 1U);
        if (first == std::string::npos || second == std::string::npos ||
            (third != std::string::npos && line.find('\t', third + 1U) != std::string::npos))
            return Result<InstructionDataset>::Failure(
                Invalid("Expected three or four TSV fields at line " + std::to_string(lineNumber)));
        examples.push_back({line.substr(0, first), line.substr(first + 1U, second - first - 1U),
                            line.substr(second + 1U, third == std::string::npos ? third : third - second - 1U),
                            third == std::string::npos ? "" : DecodeHistory(line.substr(third + 1U))});
    }
    if (file.bad()) return Result<InstructionDataset>::Failure(
        Status::Failure(ErrorCode::IoFailure, "Failed reading instruction dataset"));
    return Create(std::move(examples), tokenizer, contextLength);
}

Result<InstructionDataset> InstructionDataset::Create(
    std::vector<InstructionExample> examples, const Tokenizer& tokenizer,
    std::size_t contextLength) {
    if (examples.empty() || contextLength == 0)
        return Result<InstructionDataset>::Failure(Invalid("Empty dataset or context"));
    if (tokenizer.GetVocabulary().Size() >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        return Result<InstructionDataset>::Failure(Invalid("Vocabulary exceeds Int32 capacity"));
    std::set<std::string> prompts;
    std::vector<EncodedExample> encoded;
    encoded.reserve(examples.size());
    for (const auto& example : examples) {
        if (example.category.empty() || example.prompt.empty() || example.response.empty())
            return Result<InstructionDataset>::Failure(Invalid("Instruction fields must not be empty"));
        if (!ValidHistory(example.history))
            return Result<InstructionDataset>::Failure(Invalid("Invalid conversation history"));
        if (!prompts.insert(example.prompt).second)
            return Result<InstructionDataset>::Failure(Invalid("Duplicate instruction prompt: " + example.prompt));
        auto prompt = tokenizer.Encode(FormatPrompt(example));
        auto answer = tokenizer.Encode(" " + example.response, {false, true, false});
        if (!prompt) return Result<InstructionDataset>::Failure(prompt.Error());
        if (!answer) return Result<InstructionDataset>::Failure(answer.Error());
        if (prompt.Value().empty() || answer.Value().empty())
            return Result<InstructionDataset>::Failure(Invalid("Instruction encoded to empty tokens"));
        EncodedExample item;
        item.firstTarget = prompt.Value().size() - 1U;
        item.tokens = std::move(prompt).Value();
        item.tokens.insert(item.tokens.end(), answer.Value().begin(), answer.Value().end());
        if (item.tokens.size() - 1U > contextLength)
            return Result<InstructionDataset>::Failure(
                Invalid("Instruction exceeds context length: " + example.prompt));
        encoded.push_back(std::move(item));
    }
    return Result<InstructionDataset>::Success(
        InstructionDataset(std::move(examples), std::move(encoded)));
}

std::size_t InstructionDataset::Size() const noexcept { return mExamples.size(); }
const InstructionExample& InstructionDataset::Example(std::size_t index) const {
    return mExamples.at(index);
}

Result<InstructionBatch> InstructionDataset::Batch(
    const std::vector<std::size_t>& indices) const {
    if (indices.empty()) return Result<InstructionBatch>::Failure(Invalid("Empty instruction batch"));
    std::size_t length = 0;
    for (const auto index : indices) {
        if (index >= mEncoded.size()) return Result<InstructionBatch>::Failure(
            Status::Failure(ErrorCode::OutOfRange, "Instruction index out of range"));
        length = std::max(length, mEncoded[index].tokens.size() - 1U);
    }
    auto shape = TensorShape::Create({indices.size(), length});
    if (!shape) return Result<InstructionBatch>::Failure(shape.Error());
    auto input = Tensor::Zeros(DataType::Int32, shape.Value());
    auto target = Tensor::Zeros(DataType::Int32, shape.Value());
    if (!input) return Result<InstructionBatch>::Failure(input.Error());
    if (!target) return Result<InstructionBatch>::Failure(target.Error());
    auto* inputs = input.Value().Data<std::int32_t>();
    auto* targets = target.Value().Data<std::int32_t>();
    std::fill_n(targets, target.Value().NumElements(), IgnoredInstructionTarget);
    std::size_t active = 0;
    for (std::size_t row = 0; row < indices.size(); ++row) {
        const auto& item = mEncoded[indices[row]];
        for (std::size_t column = 0; column + 1U < item.tokens.size(); ++column) {
            const auto offset = row * length + column;
            inputs[offset] = static_cast<std::int32_t>(item.tokens[column]);
            if (column >= item.firstTarget) {
                targets[offset] = static_cast<std::int32_t>(item.tokens[column + 1U]);
                ++active;
            }
        }
    }
    return Result<InstructionBatch>::Success({
        {std::move(input).Value(), std::move(target).Value()}, active});
}

}  // namespace alaitake
