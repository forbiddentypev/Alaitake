#pragma once

#include "Core/Result.h"
#include "Core/Status.h"
#include "Model/Tokenization/Decoding.h"
#include "Model/Tokenization/Encoding.h"
#include "Model/Tokenization/Vocabulary.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace alaitake {

inline constexpr std::size_t ByteLevelBaseVocabularySize =
    SpecialTokenCount + 256U;

struct TokenizerTrainingOptions {
    std::size_t vocabularySize = 512;
    std::size_t minimumPairFrequency = 2;
};

// Byte-level BPE tokenizer with deterministic vocabulary training and
// serialization. Encoding and decoding preserve raw bytes exactly.
class Tokenizer {
public:
    static Result<Tokenizer> CreateByteLevelBpe(
        Vocabulary vocabulary,
        std::vector<BpeMerge> merges = {});

    static Result<Tokenizer> TrainByteLevelBpe(
        std::string_view corpus,
        const TokenizerTrainingOptions& options = {});

    static Result<Tokenizer> Load(const std::string& path);
    Status Save(const std::string& path) const;

    Result<std::vector<TokenId>> Encode(
        std::string_view text,
        const EncodeOptions& options = {}) const;
    Result<std::string> Decode(
        const std::vector<TokenId>& ids,
        const DecodeOptions& options = {}) const;

    const Vocabulary& GetVocabulary() const noexcept;
    const std::vector<BpeMerge>& GetMerges() const noexcept;

private:
    Tokenizer(Vocabulary vocabulary,
              std::vector<BpeMerge> merges,
              ByteLevelBpeEncoder encoder);

    Vocabulary mVocabulary;
    std::vector<BpeMerge> mMerges;
    ByteLevelBpeEncoder mEncoder;
};

}  // namespace alaitake
