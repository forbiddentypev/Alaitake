#include "Model/Tokenization/Tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

constexpr std::string_view TokenizerMagic = "ALAITAKE-TOKENIZER 1";

std::uint64_t PairKey(TokenId left, TokenId right) noexcept {
    return (static_cast<std::uint64_t>(left) << 32U) |
           static_cast<std::uint64_t>(right);
}

TokenId PairLeft(std::uint64_t key) noexcept {
    return static_cast<TokenId>(key >> 32U);
}

TokenId PairRight(std::uint64_t key) noexcept {
    return static_cast<TokenId>(key & 0xFFFFFFFFU);
}

template <typename T>
bool ParseUnsignedDecimal(std::string_view text, T& value) {
    if (text.empty()) {
        return false;
    }
    constexpr auto kMaximum = std::numeric_limits<T>::max();
    T result = 0;
    for (const char character : text) {
        if (character < '0' || character > '9') {
            return false;
        }
        const T digit = static_cast<T>(character - '0');
        if (result > (kMaximum - digit) / static_cast<T>(10)) {
            return false;
        }
        result = static_cast<T>(result * static_cast<T>(10) + digit);
    }
    value = result;
    return true;
}

std::vector<std::string_view> SplitFields(std::string_view line) {
    std::vector<std::string_view> fields;
    std::size_t position = 0;
    while (position < line.size()) {
        while (position < line.size() && line[position] == ' ') {
            ++position;
        }
        if (position >= line.size()) {
            break;
        }
        const std::size_t start = position;
        while (position < line.size() && line[position] != ' ') {
            ++position;
        }
        fields.push_back(line.substr(start, position - start));
    }
    return fields;
}

bool ReadLine(std::string_view text,
              std::size_t& position,
              std::string_view& line) {
    if (position >= text.size()) {
        return false;
    }
    const std::size_t newline = text.find('\n', position);
    if (newline == std::string_view::npos) {
        line = text.substr(position);
        position = text.size();
    } else {
        line = text.substr(position, newline - position);
        position = newline + 1U;
    }
    if (!line.empty() && line.back() == '\r') {
        line.remove_suffix(1U);
    }
    return true;
}

Result<std::string> ReadWholeFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return Result<std::string>::Failure(Status::Failure(
            ErrorCode::IoFailure, "Unable to open tokenizer file: " + path));
    }
    std::string content((std::istreambuf_iterator<char>(file)),
                        std::istreambuf_iterator<char>());
    if (file.bad()) {
        return Result<std::string>::Failure(Status::Failure(
            ErrorCode::IoFailure, "Unable to read tokenizer file: " + path));
    }
    return Result<std::string>::Success(std::move(content));
}

Status WriteWholeFile(const std::string& path, std::string_view content) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        return Status::Failure(ErrorCode::IoFailure,
                               "Unable to open tokenizer file for writing: " + path);
    }
    file.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!file) {
        return Status::Failure(ErrorCode::IoFailure,
                               "Unable to write tokenizer file: " + path);
    }
    file.close();
    if (file.fail()) {
        return Status::Failure(ErrorCode::IoFailure,
                               "Unable to close tokenizer file: " + path);
    }
    return Status::Ok();
}

}  // namespace

Result<Tokenizer> Tokenizer::CreateByteLevelBpe(
    Vocabulary vocabulary,
    std::vector<BpeMerge> merges) {
    Result<ByteLevelBpeEncoder> encoder =
        ByteLevelBpeEncoder::Create(vocabulary, merges);
    if (!encoder) {
        return Result<Tokenizer>::Failure(encoder.Error());
    }
    return Result<Tokenizer>::Success(Tokenizer(
        std::move(vocabulary), std::move(merges), std::move(encoder).Value()));
}

Result<Tokenizer> Tokenizer::TrainByteLevelBpe(
    std::string_view corpus,
    const TokenizerTrainingOptions& options) {
    if (corpus.empty()) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Cannot train a tokenizer from an empty corpus"));
    }
    if (options.vocabularySize < ByteLevelBaseVocabularySize) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Vocabulary size must include all special and byte tokens"));
    }
    if (options.minimumPairFrequency < 2U) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Minimum pair frequency must be at least two"));
    }
    if (options.vocabularySize >
        static_cast<std::size_t>(InvalidTokenId)) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Requested vocabulary size exceeds the token ID space"));
    }

    Result<Vocabulary> created = Vocabulary::Create();
    if (!created) {
        return Result<Tokenizer>::Failure(created.Error());
    }
    Vocabulary vocabulary = std::move(created).Value();
    for (std::size_t byte = 0; byte < 256U; ++byte) {
        std::string token(1U, static_cast<char>(static_cast<unsigned char>(byte)));
        const Status status = vocabulary.AddToken(std::move(token));
        if (!status) {
            return Result<Tokenizer>::Failure(status);
        }
    }

    const TokenId firstByteTokenId =
        static_cast<TokenId>(SpecialTokenCount);
    std::vector<TokenId> sequence;
    sequence.reserve(corpus.size());
    for (const char character : corpus) {
        const unsigned char byte = static_cast<unsigned char>(character);
        sequence.push_back(static_cast<TokenId>(
            firstByteTokenId + static_cast<TokenId>(byte)));
    }

    std::vector<BpeMerge> merges;
    std::unordered_map<std::uint64_t, std::size_t> pairCounts;
    std::unordered_set<std::uint64_t> learnedPairs;
    while (vocabulary.Size() < options.vocabularySize &&
           sequence.size() >= 2U) {
        pairCounts.clear();
        for (std::size_t index = 0; index + 1U < sequence.size(); ++index) {
            const std::uint64_t key =
                PairKey(sequence[index], sequence[index + 1U]);
            if (learnedPairs.find(key) == learnedPairs.end()) {
                ++pairCounts[key];
            }
        }

        bool found = false;
        std::uint64_t bestKey = 0;
        std::size_t bestCount = 0;
        for (const auto& entry : pairCounts) {
            if (!found || entry.second > bestCount ||
                (entry.second == bestCount && entry.first < bestKey)) {
                found = true;
                bestKey = entry.first;
                bestCount = entry.second;
            }
        }
        if (!found || bestCount < options.minimumPairFrequency) {
            break;
        }
        learnedPairs.insert(bestKey);

        const TokenId left = PairLeft(bestKey);
        const TokenId right = PairRight(bestKey);
        Result<std::string_view> leftTextResult = vocabulary.TokenForId(left);
        Result<std::string_view> rightTextResult = vocabulary.TokenForId(right);
        if (!leftTextResult || !rightTextResult) {
            return Result<Tokenizer>::Failure(Status::Failure(
                ErrorCode::InternalError,
                "Invalid token ID during BPE training"));
        }
        std::string mergedText;
        mergedText.reserve(leftTextResult.Value().size() +
                           rightTextResult.Value().size());
        mergedText.append(leftTextResult.Value());
        mergedText.append(rightTextResult.Value());

        TokenId mergedId = InvalidTokenId;
        if (vocabulary.ContainsToken(mergedText)) {
            Result<TokenId> existing = vocabulary.IdForToken(mergedText);
            if (!existing) {
                return Result<Tokenizer>::Failure(existing.Error());
            }
            mergedId = existing.Value();
        } else {
            const Status status = vocabulary.AddToken(std::move(mergedText));
            if (!status) {
                return Result<Tokenizer>::Failure(status);
            }
            mergedId = static_cast<TokenId>(vocabulary.Size() - 1U);
        }

        merges.push_back(BpeMerge{left, right, mergedId});

        std::vector<TokenId> mergedSequence;
        mergedSequence.reserve(sequence.size());
        std::size_t index = 0;
        while (index < sequence.size()) {
            if (index + 1U < sequence.size() &&
                sequence[index] == left &&
                sequence[index + 1U] == right) {
                mergedSequence.push_back(mergedId);
                index += 2U;
            } else {
                mergedSequence.push_back(sequence[index]);
                ++index;
            }
        }
        sequence.swap(mergedSequence);
    }

    return CreateByteLevelBpe(std::move(vocabulary), std::move(merges));
}

Result<Tokenizer> Tokenizer::Load(const std::string& path) {
    Result<std::string> content = ReadWholeFile(path);
    if (!content) {
        return Result<Tokenizer>::Failure(content.Error());
    }
    const std::string& serialized = content.Value();
    std::size_t position = 0;
    std::string_view line;

    if (!ReadLine(serialized, position, line) || line != TokenizerMagic) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Invalid tokenizer header"));
    }
    if (!ReadLine(serialized, position, line)) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Tokenizer vocabulary header is missing"));
    }
    const std::vector<std::string_view> vocabularyFields = SplitFields(line);
    std::size_t vocabularySize = 0;
    if (vocabularyFields.size() != 2U ||
        vocabularyFields[0] != "vocabulary" ||
        !ParseUnsignedDecimal(vocabularyFields[1], vocabularySize) ||
        vocabularySize == 0U ||
        vocabularySize > serialized.size() - position) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Malformed tokenizer vocabulary header"));
    }

    Result<Vocabulary> vocabulary = Vocabulary::Deserialize(
        std::string_view(serialized).substr(position, vocabularySize));
    if (!vocabulary) {
        return Result<Tokenizer>::Failure(vocabulary.Error());
    }
    position += vocabularySize;

    if (!ReadLine(serialized, position, line)) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Tokenizer merge count is missing"));
    }
    const std::vector<std::string_view> mergeCountFields = SplitFields(line);
    std::size_t mergeCount = 0;
    if (mergeCountFields.size() != 2U || mergeCountFields[0] != "merges" ||
        !ParseUnsignedDecimal(mergeCountFields[1], mergeCount)) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Malformed tokenizer merge count"));
    }
    if (mergeCount > serialized.size() - position) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Tokenizer merge count exceeds the remaining payload"));
    }

    std::vector<BpeMerge> merges;
    merges.reserve(mergeCount);
    for (std::size_t index = 0; index < mergeCount; ++index) {
        if (!ReadLine(serialized, position, line)) {
            return Result<Tokenizer>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Tokenizer merge entries are truncated"));
        }
        const std::vector<std::string_view> fields = SplitFields(line);
        BpeMerge merge;
        if (fields.size() != 3U ||
            !ParseUnsignedDecimal(fields[0], merge.left) ||
            !ParseUnsignedDecimal(fields[1], merge.right) ||
            !ParseUnsignedDecimal(fields[2], merge.merged)) {
            return Result<Tokenizer>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Malformed tokenizer merge entry"));
        }
        merges.push_back(merge);
    }

    if (position != serialized.size()) {
        return Result<Tokenizer>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Unexpected trailing tokenizer data"));
    }
    return CreateByteLevelBpe(std::move(vocabulary).Value(), std::move(merges));
}

Status Tokenizer::Save(const std::string& path) const {
    const std::string serializedVocabulary = mVocabulary.Serialize();
    std::string serialized;
    serialized.reserve(serializedVocabulary.size() + mMerges.size() * 16U + 64U);
    serialized.append(TokenizerMagic);
    serialized.push_back('\n');
    serialized.append("vocabulary ");
    serialized.append(std::to_string(serializedVocabulary.size()));
    serialized.push_back('\n');
    serialized.append(serializedVocabulary);
    serialized.append("merges ");
    serialized.append(std::to_string(mMerges.size()));
    serialized.push_back('\n');
    for (const BpeMerge& merge : mMerges) {
        serialized.append(std::to_string(merge.left));
        serialized.push_back(' ');
        serialized.append(std::to_string(merge.right));
        serialized.push_back(' ');
        serialized.append(std::to_string(merge.merged));
        serialized.push_back('\n');
    }
    return WriteWholeFile(path, serialized);
}

Result<std::vector<TokenId>> Tokenizer::Encode(
    std::string_view text,
    const EncodeOptions& options) const {
    return mEncoder.Encode(text, options);
}

Result<std::string> Tokenizer::Decode(
    const std::vector<TokenId>& ids,
    const DecodeOptions& options) const {
    return DecodeTokens(mVocabulary, ids, options);
}

const Vocabulary& Tokenizer::GetVocabulary() const noexcept {
    return mVocabulary;
}

const std::vector<BpeMerge>& Tokenizer::GetMerges() const noexcept {
    return mMerges;
}

Tokenizer::Tokenizer(Vocabulary vocabulary,
                     std::vector<BpeMerge> merges,
                     ByteLevelBpeEncoder encoder)
    : mVocabulary(std::move(vocabulary)),
      mMerges(std::move(merges)),
      mEncoder(std::move(encoder)) {}

}  // namespace alaitake
