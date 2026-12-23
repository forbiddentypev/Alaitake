#pragma once

#include "Core/Result.h"
#include "Core/Status.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace alaitake {

using TokenId = std::uint32_t;
inline constexpr TokenId InvalidTokenId = std::numeric_limits<TokenId>::max();

enum class SpecialToken : std::uint8_t {
    Pad = 0,
    Bos,
    Eos,
    Unk,
};

inline constexpr std::size_t SpecialTokenCount = 4;

std::string_view SpecialTokenName(SpecialToken token) noexcept;
std::string_view DefaultSpecialTokenText(SpecialToken token) noexcept;

struct VocabularyEntry {
    TokenId id = InvalidTokenId;
    std::string text;
    bool isSpecial = false;
};

// Stores the ordered token-to-ID mapping used by a tokenizer. A vocabulary is
// independent of the tokenization algorithm that populates its regular tokens.
class Vocabulary {
public:
    static Result<Vocabulary> Create();

    Status AddToken(std::string token);

    bool ContainsToken(std::string_view token) const noexcept;
    bool ContainsId(TokenId id) const noexcept;
    Result<TokenId> IdForToken(std::string_view token) const;
    Result<std::string_view> TokenForId(TokenId id) const;

    TokenId SpecialTokenId(SpecialToken token) const noexcept;
    bool IsSpecialToken(TokenId id) const noexcept;
    std::size_t Size() const noexcept;
    const std::vector<VocabularyEntry>& Entries() const noexcept;

    std::string Serialize() const;
    static Result<Vocabulary> Deserialize(std::string_view serialized);
    Status Save(const std::string& path) const;
    static Result<Vocabulary> Load(const std::string& path);

private:
    Vocabulary() = default;

    Status AddEntry(std::string token, bool isSpecial);

    std::vector<VocabularyEntry> mEntries;
    std::map<std::string, TokenId, std::less<>> mTokenToId;
};

}  // namespace alaitake
