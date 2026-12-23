#pragma once

#include "Core/Result.h"
#include "Model/Tokenization/Tokenizer.h"
#include "Training/DataPipeline/DataPipeline.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace alaitake {

inline constexpr std::int32_t IgnoredInstructionTarget = -100;

struct InstructionExample {
    std::string category;
    std::string prompt;
    std::string response;
    // Optional role-prefixed prior turns, separated by newlines.
    std::string history{};
};

struct InstructionBatch {
    SequenceBatch tokens;
    std::size_t activeTargets = 0;
};

// TSV records contain category, user prompt, assistant response, and an optional
// history field with escaped newlines. Prompt and padding tokens are masked.
class InstructionDataset {
public:
    static Result<InstructionDataset> Load(const std::string& path,
                                           const Tokenizer& tokenizer,
                                           std::size_t contextLength);
    static Result<InstructionDataset> Create(
        std::vector<InstructionExample> examples, const Tokenizer& tokenizer,
        std::size_t contextLength);

    std::size_t Size() const noexcept;
    const InstructionExample& Example(std::size_t index) const;
    Result<InstructionBatch> Batch(const std::vector<std::size_t>& indices) const;

    static std::string FormatPrompt(const std::string& prompt);
    static std::string FormatPrompt(const InstructionExample& example);

private:
    struct EncodedExample {
        std::vector<TokenId> tokens;
        std::size_t firstTarget = 0;
    };

    InstructionDataset(std::vector<InstructionExample> examples,
                       std::vector<EncodedExample> encoded);
    std::vector<InstructionExample> mExamples;
    std::vector<EncodedExample> mEncoded;
};

}  // namespace alaitake
