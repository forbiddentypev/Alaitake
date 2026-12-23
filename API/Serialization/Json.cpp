#include "API/Serialization/Json.h"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace alaitake::api::serialization {
namespace {

constexpr std::size_t kMaximumJsonDepth = 64U;

std::string FormatDouble(double value) {
    if (!std::isfinite(value)) {
        return "0";
    }
    char buffer[64];
    const std::to_chars_result result =
        std::to_chars(buffer, buffer + sizeof(buffer), value,
                      std::chars_format::general);
    if (result.ec != std::errc{}) {
        return "0";
    }
    return std::string(buffer, result.ptr);
}

template <typename Integer>
std::string FormatInteger(Integer value) {
    char buffer[64];
    const std::to_chars_result result =
        std::to_chars(buffer, buffer + sizeof(buffer), value);
    if (result.ec != std::errc{}) {
        return "0";
    }
    return std::string(buffer, result.ptr);
}

bool ParseDoubleLexeme(std::string_view lexeme, double& value) {
    if (lexeme.empty()) {
        return false;
    }
    const char* begin = lexeme.data();
    const char* end = begin + lexeme.size();
    const std::from_chars_result result =
        std::from_chars(begin, end, value, std::chars_format::general);
    return result.ec == std::errc{} && result.ptr == end &&
           std::isfinite(value);
}

bool ParseUnsignedLexeme(std::string_view lexeme, std::uint64_t& value) {
    if (lexeme.empty() || lexeme.front() == '-') {
        return false;
    }
    for (const char character : lexeme) {
        if (character < '0' || character > '9') {
            return false;
        }
    }
    const char* begin = lexeme.data();
    const char* end = begin + lexeme.size();
    const std::from_chars_result result =
        std::from_chars(begin, end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

bool ParseSignedLexeme(std::string_view lexeme, std::int64_t& value) {
    if (lexeme.empty()) {
        return false;
    }
    const char* begin = lexeme.data();
    const char* end = begin + lexeme.size();
    const std::from_chars_result result = std::from_chars(begin, end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

std::string HexEscape(unsigned int codePoint) {
    static constexpr char kHexDigits[] = "0123456789abcdef";
    std::string result = "\\u";
    for (int shift = 12; shift >= 0; shift -= 4) {
        result.push_back(
            kHexDigits[(codePoint >> static_cast<unsigned int>(shift)) & 0xFU]);
    }
    return result;
}

std::string EscapeString(std::string_view text) {
    std::string result;
    result.reserve(text.size() + 2U);
    result.push_back('"');
    std::size_t index = 0U;
    while (index < text.size()) {
        const unsigned char byte =
            static_cast<unsigned char>(text[index]);
        if (byte == '"') {
            result += "\\\"";
            ++index;
        } else if (byte == '\\') {
            result += "\\\\";
            ++index;
        } else if (byte == '\b') {
            result += "\\b";
            ++index;
        } else if (byte == '\f') {
            result += "\\f";
            ++index;
        } else if (byte == '\n') {
            result += "\\n";
            ++index;
        } else if (byte == '\r') {
            result += "\\r";
            ++index;
        } else if (byte == '\t') {
            result += "\\t";
            ++index;
        } else if (byte < 0x20U) {
            result += HexEscape(byte);
            ++index;
        } else if (byte < 0x80U) {
            result.push_back(static_cast<char>(byte));
            ++index;
        } else {
            std::size_t sequenceLength = 0U;
            unsigned int codePoint = 0U;
            bool valid = false;
            if (byte >= 0xC2U && byte <= 0xDFU && index + 1U < text.size()) {
                const unsigned char second =
                    static_cast<unsigned char>(text[index + 1U]);
                if (second >= 0x80U && second <= 0xBFU) {
                    sequenceLength = 2U;
                    codePoint = (static_cast<unsigned int>(byte & 0x1FU) << 6U) |
                                static_cast<unsigned int>(second & 0x3FU);
                    valid = true;
                }
            } else if (byte >= 0xE0U && byte <= 0xEFU &&
                       index + 2U < text.size()) {
                const unsigned char second =
                    static_cast<unsigned char>(text[index + 1U]);
                const unsigned char third =
                    static_cast<unsigned char>(text[index + 2U]);
                if (second >= 0x80U && second <= 0xBFU &&
                    third >= 0x80U && third <= 0xBFU) {
                    codePoint =
                        (static_cast<unsigned int>(byte & 0x0FU) << 12U) |
                        (static_cast<unsigned int>(second & 0x3FU) << 6U) |
                        static_cast<unsigned int>(third & 0x3FU);
                    valid = codePoint >= 0x800U &&
                            !(codePoint >= 0xD800U && codePoint <= 0xDFFFU);
                    sequenceLength = valid ? 3U : 0U;
                }
            } else if (byte >= 0xF0U && byte <= 0xF4U &&
                       index + 3U < text.size()) {
                const unsigned char second =
                    static_cast<unsigned char>(text[index + 1U]);
                const unsigned char third =
                    static_cast<unsigned char>(text[index + 2U]);
                const unsigned char fourth =
                    static_cast<unsigned char>(text[index + 3U]);
                if (second >= 0x80U && second <= 0xBFU &&
                    third >= 0x80U && third <= 0xBFU &&
                    fourth >= 0x80U && fourth <= 0xBFU) {
                    codePoint =
                        (static_cast<unsigned int>(byte & 0x07U) << 18U) |
                        (static_cast<unsigned int>(second & 0x3FU) << 12U) |
                        (static_cast<unsigned int>(third & 0x3FU) << 6U) |
                        static_cast<unsigned int>(fourth & 0x3FU);
                    valid = codePoint >= 0x10000U && codePoint <= 0x10FFFFU;
                    sequenceLength = valid ? 4U : 0U;
                }
            }
            if (valid) {
                result.append(text.substr(index, sequenceLength));
                index += sequenceLength;
            } else {
                result += "\\ufffd";
                ++index;
            }
        }
    }
    result.push_back('"');
    return result;
}

void SerializeInto(const JsonValue& value, std::string& output) {
    switch (value.Type()) {
        case JsonType::Null:
            output += "null";
            return;
        case JsonType::Boolean: {
            bool boolean = false;
            value.BooleanValue(boolean);
            output += boolean ? "true" : "false";
            return;
        }
        case JsonType::Number:
            output += value.RawNumber();
            return;
        case JsonType::String: {
            const std::string* text = value.StringValue();
            output += EscapeString(text != nullptr ? *text : std::string());
            return;
        }
        case JsonType::Array: {
            const JsonValue::Array* array = value.ArrayValue();
            output.push_back('[');
            if (array != nullptr) {
                for (std::size_t index = 0U; index < array->size(); ++index) {
                    if (index != 0U) {
                        output.push_back(',');
                    }
                    SerializeInto((*array)[index], output);
                }
            }
            output.push_back(']');
            return;
        }
        case JsonType::Object: {
            const JsonValue::Object* object = value.ObjectValue();
            output.push_back('{');
            if (object != nullptr) {
                bool first = true;
                for (const auto& entry : *object) {
                    if (!first) {
                        output.push_back(',');
                    }
                    first = false;
                    output += EscapeString(entry.first);
                    output.push_back(':');
                    SerializeInto(entry.second, output);
                }
            }
            output.push_back('}');
            return;
        }
    }
}

class JsonParser {
public:
    explicit JsonParser(std::string_view text) : mText(text) {}

    Result<JsonValue> ParseDocument() {
        SkipWhitespace();
        Result<JsonValue> value = ParseValue();
        if (!value) {
            return value;
        }
        SkipWhitespace();
        if (mOffset != mText.size()) {
            return Failure<JsonValue>("unexpected trailing characters");
        }
        return value;
    }

private:
    template <typename T>
    Result<T> Failure(std::string_view message) const {
        return Result<T>::Failure(Error::Make(
            ErrorCode::InvalidArgument,
            "JSON parse error at byte " + std::to_string(mOffset) + ": " +
                std::string(message)));
    }

    void SkipWhitespace() noexcept {
        while (mOffset < mText.size()) {
            const char character = mText[mOffset];
            if (character != ' ' && character != '\t' &&
                character != '\n' && character != '\r') {
                return;
            }
            ++mOffset;
        }
    }

    Result<JsonValue> ParseValue() {
        if (++mDepth > kMaximumJsonDepth) {
            --mDepth;
            return Failure<JsonValue>("maximum nesting depth exceeded");
        }
        Result<JsonValue> result = ParseValueInner();
        --mDepth;
        return result;
    }

    Result<JsonValue> ParseValueInner() {
        if (mOffset >= mText.size()) {
            return Failure<JsonValue>("unexpected end of input");
        }
        const char character = mText[mOffset];
        if (character == '{') {
            return ParseObject();
        }
        if (character == '[') {
            return ParseArray();
        }
        if (character == '"') {
            Result<std::string> string = ParseString();
            if (!string) {
                return Result<JsonValue>::Failure(string.GetError());
            }
            return Result<JsonValue>::Success(
                JsonValue::MakeString(std::move(string).Value()));
        }
        if (character == 't') {
            return ParseLiteral("true", JsonValue::MakeBoolean(true));
        }
        if (character == 'f') {
            return ParseLiteral("false", JsonValue::MakeBoolean(false));
        }
        if (character == 'n') {
            return ParseLiteral("null", JsonValue::MakeNull());
        }
        if (character == '-' ||
            (character >= '0' && character <= '9')) {
            return ParseNumber();
        }
        return Failure<JsonValue>("unexpected character");
    }

    Result<JsonValue> ParseLiteral(std::string_view literal,
                                   JsonValue value) {
        if (mText.substr(mOffset, literal.size()) != literal) {
            return Failure<JsonValue>("invalid literal");
        }
        mOffset += literal.size();
        return Result<JsonValue>::Success(std::move(value));
    }

    Result<JsonValue> ParseNumber() {
        const std::size_t start = mOffset;
        if (mText[mOffset] == '-') {
            ++mOffset;
            if (mOffset >= mText.size()) {
                return Failure<JsonValue>("incomplete number");
            }
        }
        if (mText[mOffset] == '0') {
            ++mOffset;
            if (mOffset < mText.size() && mText[mOffset] >= '0' &&
                mText[mOffset] <= '9') {
                return Failure<JsonValue>("leading zeros are not allowed");
            }
        } else if (mText[mOffset] >= '1' && mText[mOffset] <= '9') {
            while (mOffset < mText.size() && mText[mOffset] >= '0' &&
                   mText[mOffset] <= '9') {
                ++mOffset;
            }
        } else {
            return Failure<JsonValue>("invalid number");
        }
        if (mOffset < mText.size() && mText[mOffset] == '.') {
            ++mOffset;
            if (mOffset >= mText.size() || mText[mOffset] < '0' ||
                mText[mOffset] > '9') {
                return Failure<JsonValue>(
                    "fraction requires at least one digit");
            }
            while (mOffset < mText.size() && mText[mOffset] >= '0' &&
                   mText[mOffset] <= '9') {
                ++mOffset;
            }
        }
        if (mOffset < mText.size() &&
            (mText[mOffset] == 'e' || mText[mOffset] == 'E')) {
            ++mOffset;
            if (mOffset < mText.size() &&
                (mText[mOffset] == '+' || mText[mOffset] == '-')) {
                ++mOffset;
            }
            if (mOffset >= mText.size() || mText[mOffset] < '0' ||
                mText[mOffset] > '9') {
                return Failure<JsonValue>(
                    "exponent requires at least one digit");
            }
            while (mOffset < mText.size() && mText[mOffset] >= '0' &&
                   mText[mOffset] <= '9') {
                ++mOffset;
            }
        }
        const std::string_view lexeme = mText.substr(start, mOffset - start);
        double numeric = 0.0;
        if (!ParseDoubleLexeme(lexeme, numeric)) {
            return Failure<JsonValue>("number is out of range");
        }
        const std::size_t fractional = lexeme.find_first_of(".eE");
        if (fractional == std::string_view::npos) {
            std::uint64_t unsignedValue = 0U;
            if (ParseUnsignedLexeme(lexeme, unsignedValue)) {
                return Result<JsonValue>::Success(
                    JsonValue::MakeUnsigned(unsignedValue));
            }
            std::int64_t signedValue = 0;
            if (ParseSignedLexeme(lexeme, signedValue)) {
                return Result<JsonValue>::Success(
                    JsonValue::MakeInteger(signedValue));
            }
        }
        return Result<JsonValue>::Success(JsonValue::MakeNumber(numeric));
    }

    static int HexValue(char character) noexcept {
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

    Result<unsigned int> ParseHex4() {
        if (mText.size() - mOffset < 4U) {
            return Failure<unsigned int>("incomplete unicode escape");
        }
        unsigned int value = 0U;
        for (std::size_t index = 0U; index < 4U; ++index) {
            const int digit = HexValue(mText[mOffset + index]);
            if (digit < 0) {
                return Failure<unsigned int>("invalid unicode escape");
            }
            value = (value << 4U) | static_cast<unsigned int>(digit);
        }
        mOffset += 4U;
        return Result<unsigned int>::Success(value);
    }

    static void AppendUtf8(unsigned int codePoint, std::string& output) {
        if (codePoint <= 0x7FU) {
            output.push_back(static_cast<char>(codePoint));
        } else if (codePoint <= 0x7FFU) {
            output.push_back(
                static_cast<char>(0xC0U | (codePoint >> 6U)));
            output.push_back(
                static_cast<char>(0x80U | (codePoint & 0x3FU)));
        } else if (codePoint <= 0xFFFFU) {
            output.push_back(
                static_cast<char>(0xE0U | (codePoint >> 12U)));
            output.push_back(
                static_cast<char>(0x80U | ((codePoint >> 6U) & 0x3FU)));
            output.push_back(
                static_cast<char>(0x80U | (codePoint & 0x3FU)));
        } else {
            output.push_back(
                static_cast<char>(0xF0U | (codePoint >> 18U)));
            output.push_back(
                static_cast<char>(0x80U | ((codePoint >> 12U) & 0x3FU)));
            output.push_back(
                static_cast<char>(0x80U | ((codePoint >> 6U) & 0x3FU)));
            output.push_back(
                static_cast<char>(0x80U | (codePoint & 0x3FU)));
        }
    }

    Result<std::string> ParseString() {
        ++mOffset;  // opening quote
        std::string output;
        while (mOffset < mText.size()) {
            const unsigned char byte =
                static_cast<unsigned char>(mText[mOffset]);
            if (byte == '"') {
                ++mOffset;
                return Result<std::string>::Success(std::move(output));
            }
            if (byte == '\\') {
                ++mOffset;
                if (mOffset >= mText.size()) {
                    return Failure<std::string>("unterminated escape");
                }
                const char escaped = mText[mOffset++];
                switch (escaped) {
                    case '"':
                        output.push_back('"');
                        break;
                    case '\\':
                        output.push_back('\\');
                        break;
                    case '/':
                        output.push_back('/');
                        break;
                    case 'b':
                        output.push_back('\b');
                        break;
                    case 'f':
                        output.push_back('\f');
                        break;
                    case 'n':
                        output.push_back('\n');
                        break;
                    case 'r':
                        output.push_back('\r');
                        break;
                    case 't':
                        output.push_back('\t');
                        break;
                    case 'u': {
                        Result<unsigned int> first = ParseHex4();
                        if (!first) {
                            return Result<std::string>::Failure(
                                first.GetError());
                        }
                        unsigned int codePoint = first.Value();
                        if (codePoint >= 0xD800U && codePoint <= 0xDBFFU) {
                            if (mText.size() - mOffset < 2U ||
                                mText[mOffset] != '\\' ||
                                mText[mOffset + 1U] != 'u') {
                                return Failure<std::string>(
                                    "high surrogate requires a low surrogate");
                            }
                            mOffset += 2U;
                            Result<unsigned int> second = ParseHex4();
                            if (!second) {
                                return Result<std::string>::Failure(
                                    second.GetError());
                            }
                            if (second.Value() < 0xDC00U ||
                                second.Value() > 0xDFFFU) {
                                return Failure<std::string>(
                                    "invalid low surrogate");
                            }
                            codePoint = 0x10000U +
                                        ((codePoint - 0xD800U) << 10U) +
                                        (second.Value() - 0xDC00U);
                        } else if (codePoint >= 0xDC00U &&
                                   codePoint <= 0xDFFFU) {
                            return Failure<std::string>(
                                "unexpected low surrogate");
                        }
                        AppendUtf8(codePoint, output);
                        break;
                    }
                    default:
                        return Failure<std::string>(
                            "invalid string escape");
                }
                continue;
            }
            if (byte < 0x20U) {
                return Failure<std::string>(
                    "unescaped control character in string");
            }
            if (byte < 0x80U) {
                output.push_back(static_cast<char>(byte));
                ++mOffset;
                continue;
            }

            std::size_t length = 0U;
            if (byte >= 0xC2U && byte <= 0xDFU) {
                length = 2U;
            } else if (byte >= 0xE0U && byte <= 0xEFU) {
                length = 3U;
            } else if (byte >= 0xF0U && byte <= 0xF4U) {
                length = 4U;
            } else {
                return Failure<std::string>("invalid UTF-8 in string");
            }
            if (mText.size() - mOffset < length) {
                return Failure<std::string>("truncated UTF-8 in string");
            }
            for (std::size_t index = 1U; index < length; ++index) {
                const unsigned char continuation = static_cast<unsigned char>(
                    mText[mOffset + index]);
                if (continuation < 0x80U || continuation > 0xBFU) {
                    return Failure<std::string>("invalid UTF-8 in string");
                }
            }
            if (length == 3U) {
                const unsigned char second =
                    static_cast<unsigned char>(mText[mOffset + 1U]);
                if ((byte == 0xE0U && second < 0xA0U) ||
                    (byte == 0xEDU && second >= 0xA0U)) {
                    return Failure<std::string>("invalid UTF-8 in string");
                }
            } else if (length == 4U) {
                const unsigned char second =
                    static_cast<unsigned char>(mText[mOffset + 1U]);
                if ((byte == 0xF0U && second < 0x90U) ||
                    (byte == 0xF4U && second >= 0x90U)) {
                    return Failure<std::string>("invalid UTF-8 in string");
                }
            }
            output.append(mText.substr(mOffset, length));
            mOffset += length;
        }
        return Failure<std::string>("unterminated string");
    }

    Result<JsonValue> ParseArray() {
        ++mOffset;  // '['
        JsonValue::Array values;
        SkipWhitespace();
        if (mOffset < mText.size() && mText[mOffset] == ']') {
            ++mOffset;
            return Result<JsonValue>::Success(
                JsonValue::MakeArray(std::move(values)));
        }
        while (true) {
            SkipWhitespace();
            Result<JsonValue> value = ParseValue();
            if (!value) {
                return value;
            }
            values.push_back(std::move(value).Value());
            SkipWhitespace();
            if (mOffset >= mText.size()) {
                return Failure<JsonValue>("unterminated array");
            }
            if (mText[mOffset] == ',') {
                ++mOffset;
                continue;
            }
            if (mText[mOffset] == ']') {
                ++mOffset;
                return Result<JsonValue>::Success(
                    JsonValue::MakeArray(std::move(values)));
            }
            return Failure<JsonValue>("expected ',' or ']' in array");
        }
    }

    Result<JsonValue> ParseObject() {
        ++mOffset;  // '{'
        JsonValue::Object object;
        SkipWhitespace();
        if (mOffset < mText.size() && mText[mOffset] == '}') {
            ++mOffset;
            return Result<JsonValue>::Success(
                JsonValue::MakeObject(std::move(object)));
        }
        while (true) {
            SkipWhitespace();
            if (mOffset >= mText.size() || mText[mOffset] != '"') {
                return Failure<JsonValue>("expected object key string");
            }
            Result<std::string> key = ParseString();
            if (!key) {
                return Result<JsonValue>::Failure(key.GetError());
            }
            SkipWhitespace();
            if (mOffset >= mText.size() || mText[mOffset] != ':') {
                return Failure<JsonValue>("expected ':' after object key");
            }
            ++mOffset;
            SkipWhitespace();
            Result<JsonValue> value = ParseValue();
            if (!value) {
                return value;
            }
            if (object.find(key.Value()) != object.end()) {
                return Failure<JsonValue>("duplicate object key");
            }
            object.emplace(std::move(key).Value(),
                           std::move(value).Value());
            SkipWhitespace();
            if (mOffset >= mText.size()) {
                return Failure<JsonValue>("unterminated object");
            }
            if (mText[mOffset] == ',') {
                ++mOffset;
                continue;
            }
            if (mText[mOffset] == '}') {
                ++mOffset;
                return Result<JsonValue>::Success(
                    JsonValue::MakeObject(std::move(object)));
            }
            return Failure<JsonValue>("expected ',' or '}' in object");
        }
    }

    std::string_view mText;
    std::size_t mOffset = 0U;
    std::size_t mDepth = 0U;
};

}  // namespace

JsonValue::JsonValue(Storage storage) : mStorage(std::move(storage)) {}

JsonValue JsonValue::MakeNull() {
    return JsonValue(std::nullptr_t{});
}

JsonValue JsonValue::MakeBoolean(bool value) {
    return JsonValue(value);
}

JsonValue JsonValue::MakeNumber(double value) {
    return JsonValue(NumberStorage{FormatDouble(value)});
}

JsonValue JsonValue::MakeUnsigned(std::uint64_t value) {
    return JsonValue(NumberStorage{FormatInteger(value)});
}

JsonValue JsonValue::MakeInteger(std::int64_t value) {
    return JsonValue(NumberStorage{FormatInteger(value)});
}

JsonValue JsonValue::MakeString(std::string value) {
    return JsonValue(std::move(value));
}

JsonValue JsonValue::MakeArray(Array values) {
    return JsonValue(std::move(values));
}

JsonValue JsonValue::MakeObject(Object values) {
    return JsonValue(std::move(values));
}

JsonType JsonValue::Type() const noexcept {
    if (std::holds_alternative<std::nullptr_t>(mStorage)) {
        return JsonType::Null;
    }
    if (std::holds_alternative<bool>(mStorage)) {
        return JsonType::Boolean;
    }
    if (std::holds_alternative<NumberStorage>(mStorage)) {
        return JsonType::Number;
    }
    if (std::holds_alternative<std::string>(mStorage)) {
        return JsonType::String;
    }
    if (std::holds_alternative<Array>(mStorage)) {
        return JsonType::Array;
    }
    return JsonType::Object;
}

bool JsonValue::IsNull() const noexcept {
    return std::holds_alternative<std::nullptr_t>(mStorage);
}

bool JsonValue::IsBoolean() const noexcept {
    return std::holds_alternative<bool>(mStorage);
}

bool JsonValue::IsNumber() const noexcept {
    return std::holds_alternative<NumberStorage>(mStorage);
}

bool JsonValue::IsString() const noexcept {
    return std::holds_alternative<std::string>(mStorage);
}

bool JsonValue::IsArray() const noexcept {
    return std::holds_alternative<Array>(mStorage);
}

bool JsonValue::IsObject() const noexcept {
    return std::holds_alternative<Object>(mStorage);
}

bool JsonValue::BooleanValue(bool& value) const noexcept {
    const bool* boolean = std::get_if<bool>(&mStorage);
    if (boolean == nullptr) {
        return false;
    }
    value = *boolean;
    return true;
}

bool JsonValue::NumberValue(double& value) const noexcept {
    const NumberStorage* number = std::get_if<NumberStorage>(&mStorage);
    if (number == nullptr) {
        return false;
    }
    return ParseDoubleLexeme(number->lexeme, value);
}

bool JsonValue::UnsignedValue(std::uint64_t& value) const noexcept {
    const NumberStorage* number = std::get_if<NumberStorage>(&mStorage);
    if (number == nullptr) {
        return false;
    }
    return ParseUnsignedLexeme(number->lexeme, value);
}

bool JsonValue::IntegerValue(std::int64_t& value) const noexcept {
    const NumberStorage* number = std::get_if<NumberStorage>(&mStorage);
    if (number == nullptr) {
        return false;
    }
    return ParseSignedLexeme(number->lexeme, value);
}

const std::string* JsonValue::StringValue() const noexcept {
    return std::get_if<std::string>(&mStorage);
}

const JsonValue::Array* JsonValue::ArrayValue() const noexcept {
    return std::get_if<Array>(&mStorage);
}

const JsonValue::Object* JsonValue::ObjectValue() const noexcept {
    return std::get_if<Object>(&mStorage);
}

const std::string& JsonValue::RawNumber() const noexcept {
    const NumberStorage* number = std::get_if<NumberStorage>(&mStorage);
    if (number == nullptr) {
        static const std::string kZero = "0";
        return kZero;
    }
    return number->lexeme;
}

Result<JsonValue> ParseJson(std::string_view text) {
    JsonParser parser(text);
    return parser.ParseDocument();
}

std::string SerializeJson(const JsonValue& value) {
    std::string output;
    SerializeInto(value, output);
    return output;
}

}  // namespace alaitake::api::serialization
