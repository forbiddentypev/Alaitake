#include "Model/Tokenization/Vocabulary.h"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

constexpr std::string_view VocabularyMagic = "ALAITAKE-VOCABULARY 1";

void AppendNumber(std::string& output, std::size_t value) {
    output.append(std::to_string(value));
}

void AppendHex(std::string& output, std::string_view bytes) {
    constexpr char kHexDigits[] = "0123456789abcdef";
    output.reserve(output.size() + bytes.size() * 2);
    for (const char character : bytes) {
        const unsigned char byte = static_cast<unsigned char>(character);
        output.push_back(kHexDigits[byte >> 4U]);
        output.push_back(kHexDigits[byte & 0x0FU]);
    }
}

int HexValue(char character) noexcept {
    if (character >= '0' && character <= '9') {
        return character - '0';
    }
    if (character >= 'a' && character <= 'f') {
        return character - 'a' + 10;
    }
    if (character >= 'A' && character <= 'F') {
        return character - 'A' + 10;
    }
    return -1;
}

bool DecodeHex(std::string_view hex, std::string& output) {
    if (hex.empty() || (hex.size() % 2U) != 0U) {
        return false;
    }
    output.clear();
    output.reserve(hex.size() / 2U);
    for (std::size_t index = 0; index < hex.size(); index += 2U) {
        const int high = HexValue(hex[index]);
        const int low = HexValue(hex[index + 1U]);
        if (high < 0 || low < 0) {
            return false;
        }
        output.push_back(static_cast<char>((high << 4) | low));
    }
    return true;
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
            ErrorCode::IoFailure, "Unable to open file: " + path));
    }
    std::string content((std::istreambuf_iterator<char>(file)),
                        std::istreambuf_iterator<char>());
    if (file.bad()) {
        return Result<std::string>::Failure(Status::Failure(
            ErrorCode::IoFailure, "Unable to read file: " + path));
    }
    return Result<std::string>::Success(std::move(content));
}

Status WriteWholeFile(const std::string& path, std::string_view content) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        return Status::Failure(ErrorCode::IoFailure,
                               "Unable to open file for writing: " + path);
    }
    file.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!file) {
        return Status::Failure(ErrorCode::IoFailure,
                               "Unable to write file: " + path);
    }
    file.close();
    if (file.fail()) {
        return Status::Failure(ErrorCode::IoFailure,
                               "Unable to close file after writing: " + path);
    }
    return Status::Ok();
}

int SpecialTokenIndex(SpecialToken token) noexcept {
    return static_cast<int>(token);
}

bool ParseSpecialTokenName(std::string_view name, SpecialToken& token) noexcept {
    for (std::size_t index = 0; index < SpecialTokenCount; ++index) {
        const SpecialToken candidate = static_cast<SpecialToken>(index);
        if (SpecialTokenName(candidate) == name) {
            token = candidate;
            return true;
        }
    }
    return false;
}

}  // namespace

std::string_view SpecialTokenName(SpecialToken token) noexcept {
    switch (token) {
        case SpecialToken::Pad:
            return "pad";
        case SpecialToken::Bos:
            return "bos";
        case SpecialToken::Eos:
            return "eos";
        case SpecialToken::Unk:
            return "unk";
    }
    return "";
}

std::string_view DefaultSpecialTokenText(SpecialToken token) noexcept {
    switch (token) {
        case SpecialToken::Pad:
            return "<pad>";
        case SpecialToken::Bos:
            return "<bos>";
        case SpecialToken::Eos:
            return "<eos>";
        case SpecialToken::Unk:
            return "<unk>";
    }
    return "";
}

Result<Vocabulary> Vocabulary::Create() {
    Vocabulary vocabulary;
    for (std::size_t index = 0; index < SpecialTokenCount; ++index) {
        const SpecialToken token = static_cast<SpecialToken>(index);
        const Status status = vocabulary.AddEntry(
            std::string(DefaultSpecialTokenText(token)), true);
        if (!status) {
            return Result<Vocabulary>::Failure(status);
        }
    }
    return Result<Vocabulary>::Success(std::move(vocabulary));
}

Status Vocabulary::AddToken(std::string token) {
    if (token.empty()) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Vocabulary tokens must not be empty");
    }
    if (ContainsToken(token)) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Vocabulary token already exists");
    }
    return AddEntry(std::move(token), false);
}

Status Vocabulary::AddEntry(std::string token, bool isSpecial) {
    if (token.empty()) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Vocabulary tokens must not be empty");
    }
    if (ContainsToken(token)) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Vocabulary token already exists");
    }
    if (mEntries.size() >= static_cast<std::size_t>(InvalidTokenId)) {
        return Status::Failure(ErrorCode::OutOfRange,
                               "Vocabulary has exhausted the token ID space");
    }

    const TokenId id = static_cast<TokenId>(mEntries.size());
    const auto insertResult = mTokenToId.emplace(token, id);
    if (!insertResult.second) {
        return Status::Failure(ErrorCode::InternalError,
                               "Unable to register vocabulary token mapping");
    }
    VocabularyEntry entry;
    entry.id = id;
    entry.text = std::move(token);
    entry.isSpecial = isSpecial;
    mEntries.push_back(std::move(entry));
    return Status::Ok();
}

bool Vocabulary::ContainsToken(std::string_view token) const noexcept {
    return mTokenToId.find(token) != mTokenToId.end();
}

bool Vocabulary::ContainsId(TokenId id) const noexcept {
    return static_cast<std::size_t>(id) < mEntries.size();
}

Result<TokenId> Vocabulary::IdForToken(std::string_view token) const {
    const auto iterator = mTokenToId.find(token);
    if (iterator == mTokenToId.end()) {
        return Result<TokenId>::Failure(Status::Failure(
            ErrorCode::NotFound, "Token is not present in the vocabulary"));
    }
    return Result<TokenId>::Success(iterator->second);
}

Result<std::string_view> Vocabulary::TokenForId(TokenId id) const {
    if (!ContainsId(id)) {
        return Result<std::string_view>::Failure(Status::Failure(
            ErrorCode::NotFound, "Token ID is not present in the vocabulary"));
    }
    return Result<std::string_view>::Success(
        mEntries[static_cast<std::size_t>(id)].text);
}

TokenId Vocabulary::SpecialTokenId(SpecialToken token) const noexcept {
    return static_cast<TokenId>(token);
}

bool Vocabulary::IsSpecialToken(TokenId id) const noexcept {
    return id < static_cast<TokenId>(SpecialTokenCount);
}

std::size_t Vocabulary::Size() const noexcept {
    return mEntries.size();
}

const std::vector<VocabularyEntry>& Vocabulary::Entries() const noexcept {
    return mEntries;
}

std::string Vocabulary::Serialize() const {
    std::string output;
    output.reserve(mEntries.size() * 16U + 128U);
    output.append(VocabularyMagic);
    output.push_back('\n');

    for (std::size_t index = 0; index < SpecialTokenCount; ++index) {
        const SpecialToken token = static_cast<SpecialToken>(index);
        output.append("special ");
        output.append(SpecialTokenName(token));
        output.push_back(' ');
        AppendNumber(output, static_cast<std::size_t>(SpecialTokenId(token)));
        output.push_back('\n');
    }

    output.append("size ");
    AppendNumber(output, mEntries.size());
    output.push_back('\n');

    for (const VocabularyEntry& entry : mEntries) {
        output.append("token ");
        AppendNumber(output, static_cast<std::size_t>(entry.id));
        output.append(entry.isSpecial ? " special " : " regular ");
        AppendHex(output, entry.text);
        output.push_back('\n');
    }
    return output;
}

Result<Vocabulary> Vocabulary::Deserialize(std::string_view serialized) {
    std::size_t position = 0;
    std::string_view line;

    if (!ReadLine(serialized, position, line) || line != VocabularyMagic) {
        return Result<Vocabulary>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Invalid vocabulary header"));
    }

    bool roleSeen[SpecialTokenCount] = {false, false, false, false};
    for (std::size_t index = 0; index < SpecialTokenCount; ++index) {
        if (!ReadLine(serialized, position, line)) {
            return Result<Vocabulary>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Vocabulary special tokens are truncated"));
        }
        const std::vector<std::string_view> fields = SplitFields(line);
        if (fields.size() != 3U || fields[0] != "special") {
            return Result<Vocabulary>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Malformed vocabulary special token line"));
        }
        SpecialToken token = SpecialToken::Pad;
        TokenId id = InvalidTokenId;
        if (!ParseSpecialTokenName(fields[1], token) ||
            !ParseUnsignedDecimal(fields[2], id)) {
            return Result<Vocabulary>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Malformed vocabulary special token entry"));
        }
        const std::size_t roleIndex = static_cast<std::size_t>(SpecialTokenIndex(token));
        if (roleIndex >= SpecialTokenCount || roleSeen[roleIndex] ||
            id != static_cast<TokenId>(roleIndex)) {
            return Result<Vocabulary>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Inconsistent vocabulary special token mapping"));
        }
        roleSeen[roleIndex] = true;
    }

    if (!ReadLine(serialized, position, line)) {
        return Result<Vocabulary>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Vocabulary size line is missing"));
    }
    const std::vector<std::string_view> sizeFields = SplitFields(line);
    std::size_t declaredSize = 0;
    if (sizeFields.size() != 2U || sizeFields[0] != "size" ||
        !ParseUnsignedDecimal(sizeFields[1], declaredSize) ||
        declaredSize < SpecialTokenCount ||
        declaredSize > static_cast<std::size_t>(InvalidTokenId)) {
        return Result<Vocabulary>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Malformed vocabulary size line"));
    }

    Result<Vocabulary> created = Create();
    if (!created) {
        return created;
    }
    Vocabulary vocabulary = std::move(created).Value();

    for (std::size_t index = 0; index < declaredSize; ++index) {
        if (!ReadLine(serialized, position, line)) {
            return Result<Vocabulary>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Vocabulary entries are truncated"));
        }
        const std::vector<std::string_view> fields = SplitFields(line);
        if (fields.size() != 4U || fields[0] != "token") {
            return Result<Vocabulary>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Malformed vocabulary token line"));
        }

        TokenId id = InvalidTokenId;
        if (!ParseUnsignedDecimal(fields[1], id) ||
            id != static_cast<TokenId>(index)) {
            return Result<Vocabulary>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Vocabulary token IDs must be contiguous"));
        }

        const bool isSpecial = fields[2] == "special";
        if (!isSpecial && fields[2] != "regular") {
            return Result<Vocabulary>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Unknown vocabulary token kind"));
        }
        if (isSpecial != (index < SpecialTokenCount)) {
            return Result<Vocabulary>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Vocabulary token kind conflicts with its ID"));
        }

        std::string token;
        if (!DecodeHex(fields[3], token)) {
            return Result<Vocabulary>::Failure(Status::Failure(
                ErrorCode::InvalidArgument, "Malformed vocabulary token encoding"));
        }

        if (isSpecial) {
            const SpecialToken special = static_cast<SpecialToken>(index);
            if (token != DefaultSpecialTokenText(special)) {
                return Result<Vocabulary>::Failure(Status::Failure(
                    ErrorCode::InvalidArgument,
                    "Vocabulary special token text does not match its role"));
            }
            continue;
        }

        const Status status = vocabulary.AddToken(std::move(token));
        if (!status) {
            return Result<Vocabulary>::Failure(status);
        }
    }

    if (position != serialized.size()) {
        return Result<Vocabulary>::Failure(Status::Failure(
            ErrorCode::InvalidArgument, "Unexpected trailing vocabulary data"));
    }
    return Result<Vocabulary>::Success(std::move(vocabulary));
}

Status Vocabulary::Save(const std::string& path) const {
    return WriteWholeFile(path, Serialize());
}

Result<Vocabulary> Vocabulary::Load(const std::string& path) {
    Result<std::string> content = ReadWholeFile(path);
    if (!content) {
        return Result<Vocabulary>::Failure(content.Error());
    }
    return Deserialize(content.Value());
}

}  // namespace alaitake
