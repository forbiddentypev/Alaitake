#include "Model/Tokenization/Encoding.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

std::uint64_t PairKey(TokenId left, TokenId right) noexcept {
    return (static_cast<std::uint64_t>(left) << 32U) |
           static_cast<std::uint64_t>(right);
}

}  // namespace

Result<ByteLevelBpeEncoder> ByteLevelBpeEncoder::Create(
    const Vocabulary& vocabulary,
    const std::vector<BpeMerge>& merges) {
    std::array<TokenId, 256> byteTokenIds;
    byteTokenIds.fill(InvalidTokenId);
    for (const VocabularyEntry& entry : vocabulary.Entries()) {
        if (entry.isSpecial || entry.text.size() != 1U) {
            continue;
        }
        const unsigned char byte = static_cast<unsigned char>(entry.text[0]);
        byteTokenIds[static_cast<std::size_t>(byte)] = entry.id;
    }

    std::array<std::string, SpecialTokenCount> specialTokenTexts;
    for (std::size_t index = 0; index < SpecialTokenCount; ++index) {
        const SpecialToken special = static_cast<SpecialToken>(index);
        const Result<std::string_view> text =
            vocabulary.TokenForId(vocabulary.SpecialTokenId(special));
        if (!text) {
            return Result<ByteLevelBpeEncoder>::Failure(text.Error());
        }
        specialTokenTexts[index] = std::string(text.Value());
    }

    std::vector<bool> available(vocabulary.Size(), false);
    for (std::size_t index = 0; index < SpecialTokenCount; ++index) {
        available[index] = false;
    }
    for (const TokenId id : byteTokenIds) {
        if (id != InvalidTokenId) {
            available[static_cast<std::size_t>(id)] = true;
        }
    }

    std::unordered_map<std::uint64_t, MergeApplication> applications;
    applications.reserve(merges.size());
    for (std::size_t index = 0; index < merges.size(); ++index) {
        const BpeMerge& merge = merges[index];
        if (!vocabulary.ContainsId(merge.left) ||
            !vocabulary.ContainsId(merge.right) ||
            !vocabulary.ContainsId(merge.merged)) {
            return Result<ByteLevelBpeEncoder>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "BPE merge refers to an unknown vocabulary token"));
        }
        if (vocabulary.IsSpecialToken(merge.left) ||
            vocabulary.IsSpecialToken(merge.right) ||
            vocabulary.IsSpecialToken(merge.merged)) {
            return Result<ByteLevelBpeEncoder>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "BPE merges cannot contain special tokens"));
        }
        if (!available[static_cast<std::size_t>(merge.left)] ||
            !available[static_cast<std::size_t>(merge.right)]) {
            return Result<ByteLevelBpeEncoder>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "BPE merge input is not available before its merge rank"));
        }

        const Result<std::string_view> leftText =
            vocabulary.TokenForId(merge.left);
        const Result<std::string_view> rightText =
            vocabulary.TokenForId(merge.right);
        const Result<std::string_view> mergedText =
            vocabulary.TokenForId(merge.merged);
        if (!leftText || !rightText || !mergedText) {
            return Result<ByteLevelBpeEncoder>::Failure(Status::Failure(
                ErrorCode::InternalError,
                "Unable to retrieve vocabulary text for a BPE merge"));
        }

        std::string expected;
        expected.reserve(leftText.Value().size() + rightText.Value().size());
        expected.append(leftText.Value());
        expected.append(rightText.Value());
        if (expected != mergedText.Value()) {
            return Result<ByteLevelBpeEncoder>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "BPE merge output text does not equal its concatenated inputs"));
        }

        const std::uint64_t key = PairKey(merge.left, merge.right);
        if (applications.find(key) != applications.end()) {
            return Result<ByteLevelBpeEncoder>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Duplicate BPE merge pair"));
        }

        MergeApplication application;
        application.merged = merge.merged;
        application.rank = index;
        applications.emplace(key, application);
        available[static_cast<std::size_t>(merge.merged)] = true;
    }

    return Result<ByteLevelBpeEncoder>::Success(ByteLevelBpeEncoder(
        byteTokenIds, std::move(specialTokenTexts),
        vocabulary.SpecialTokenId(SpecialToken::Unk), std::move(applications)));
}

ByteLevelBpeEncoder::ByteLevelBpeEncoder(
    std::array<TokenId, 256> byteTokenIds,
    std::array<std::string, SpecialTokenCount> specialTokenTexts,
    TokenId unknownTokenId,
    std::unordered_map<std::uint64_t, MergeApplication> applications)
    : mByteTokenIds(byteTokenIds),
      mSpecialTokenTexts(std::move(specialTokenTexts)),
      mUnknownTokenId(unknownTokenId),
      mApplications(std::move(applications)) {}

Result<std::vector<TokenId>> ByteLevelBpeEncoder::Encode(
    std::string_view text,
    const EncodeOptions& options) const {
    std::vector<TokenId> ids;
    if (options.addBeginningOfSequence) {
        ids.push_back(static_cast<TokenId>(SpecialToken::Bos));
    }

    if (options.parseSpecialTokens) {
        std::size_t segmentStart = 0;
        std::size_t position = 0;
        while (position < text.size()) {
            std::size_t matchedLength = 0;
            TokenId matchedId = InvalidTokenId;
            for (std::size_t index = 0; index < SpecialTokenCount; ++index) {
                const std::string& special = mSpecialTokenTexts[index];
                if (special.size() <= matchedLength ||
                    position + special.size() > text.size()) {
                    continue;
                }
                if (text.compare(position, special.size(), special) == 0) {
                    matchedLength = special.size();
                    matchedId = static_cast<TokenId>(index);
                }
            }

            if (matchedLength == 0) {
                ++position;
                continue;
            }

            EncodeSegment(text.substr(segmentStart, position - segmentStart), ids);
            ids.push_back(matchedId);
            position += matchedLength;
            segmentStart = position;
        }
        EncodeSegment(text.substr(segmentStart), ids);
    } else {
        EncodeSegment(text, ids);
    }

    if (options.addEndOfSequence) {
        ids.push_back(static_cast<TokenId>(SpecialToken::Eos));
    }
    return Result<std::vector<TokenId>>::Success(std::move(ids));
}

void ByteLevelBpeEncoder::EncodeSegment(std::string_view segment,
                                        std::vector<TokenId>& ids) const {
    const std::size_t segmentStart = ids.size();
    for (const char character : segment) {
        const unsigned char byte = static_cast<unsigned char>(character);
        const TokenId id = mByteTokenIds[static_cast<std::size_t>(byte)];
        ids.push_back(id != InvalidTokenId ? id : mUnknownTokenId);
    }

    while (ids.size() - segmentStart >= 2U) {
        bool found = false;
        std::size_t bestRank = std::numeric_limits<std::size_t>::max();
        TokenId bestLeft = InvalidTokenId;
        TokenId bestRight = InvalidTokenId;
        TokenId bestMerged = InvalidTokenId;

        for (std::size_t position = segmentStart; position + 1U < ids.size();
             ++position) {
            const std::uint64_t key = PairKey(ids[position], ids[position + 1U]);
            const auto iterator = mApplications.find(key);
            if (iterator == mApplications.end()) {
                continue;
            }
            if (!found || iterator->second.rank < bestRank) {
                found = true;
                bestRank = iterator->second.rank;
                bestLeft = ids[position];
                bestRight = ids[position + 1U];
                bestMerged = iterator->second.merged;
            }
        }

        if (!found) {
            break;
        }

        std::vector<TokenId> merged;
        merged.reserve(ids.size() - segmentStart);
        std::size_t position = segmentStart;
        while (position < ids.size()) {
            if (position + 1U < ids.size() && ids[position] == bestLeft &&
                ids[position + 1U] == bestRight) {
                merged.push_back(bestMerged);
                position += 2U;
            } else {
                merged.push_back(ids[position]);
                ++position;
            }
        }
        ids.resize(segmentStart);
        ids.insert(ids.end(), merged.begin(), merged.end());
    }
}

}  // namespace alaitake
