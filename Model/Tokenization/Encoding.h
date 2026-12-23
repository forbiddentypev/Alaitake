#pragma once

#include "Core/Result.h"
#include "Model/Tokenization/Vocabulary.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace alaitake {

struct BpeMerge {
    TokenId left = InvalidTokenId;
    TokenId right = InvalidTokenId;
    TokenId merged = InvalidTokenId;
};

struct EncodeOptions {
    bool addBeginningOfSequence = false;
    bool addEndOfSequence = false;
    bool parseSpecialTokens = false;
};

// Encodes UTF-8 or arbitrary byte text with a byte-level BPE vocabulary. Raw
// bytes are preserved without Unicode normalization.
class ByteLevelBpeEncoder {
public:
    static Result<ByteLevelBpeEncoder> Create(
        const Vocabulary& vocabulary,
        const std::vector<BpeMerge>& merges);

    Result<std::vector<TokenId>> Encode(
        std::string_view text,
        const EncodeOptions& options = {}) const;

private:
    struct MergeApplication {
        TokenId merged = InvalidTokenId;
        std::size_t rank = 0;
    };

    ByteLevelBpeEncoder(
        std::array<TokenId, 256> byteTokenIds,
        std::array<std::string, SpecialTokenCount> specialTokenTexts,
        TokenId unknownTokenId,
        std::unordered_map<std::uint64_t, MergeApplication> applications);

    void EncodeSegment(std::string_view segment,
                       std::vector<TokenId>& ids) const;

    std::array<TokenId, 256> mByteTokenIds;
    std::array<std::string, SpecialTokenCount> mSpecialTokenTexts;
    TokenId mUnknownTokenId = InvalidTokenId;
    std::unordered_map<std::uint64_t, MergeApplication> mApplications;
};

}  // namespace alaitake
