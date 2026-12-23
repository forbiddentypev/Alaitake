#pragma once

#include "Alaitake/API/Result.h"

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace alaitake::api::serialization {

enum class JsonType {
    Null,
    Boolean,
    Number,
    String,
    Array,
    Object,
};

// Small dependency-free JSON value used by the API serialization layer. Number
// lexemes are retained so unsigned 64-bit seeds and integer identifiers round
// trip exactly. Object keys are sorted for deterministic output.
class JsonValue {
public:
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue, std::less<>>;

    static JsonValue MakeNull();
    static JsonValue MakeBoolean(bool value);
    static JsonValue MakeNumber(double value);
    static JsonValue MakeUnsigned(std::uint64_t value);
    static JsonValue MakeInteger(std::int64_t value);
    static JsonValue MakeString(std::string value);
    static JsonValue MakeArray(Array values);
    static JsonValue MakeObject(Object values);

    JsonType Type() const noexcept;
    bool IsNull() const noexcept;
    bool IsBoolean() const noexcept;
    bool IsNumber() const noexcept;
    bool IsString() const noexcept;
    bool IsArray() const noexcept;
    bool IsObject() const noexcept;

    bool BooleanValue(bool& value) const noexcept;
    bool NumberValue(double& value) const noexcept;
    bool UnsignedValue(std::uint64_t& value) const noexcept;
    bool IntegerValue(std::int64_t& value) const noexcept;
    const std::string* StringValue() const noexcept;
    const Array* ArrayValue() const noexcept;
    const Object* ObjectValue() const noexcept;
    const std::string& RawNumber() const noexcept;

private:
    struct NumberStorage {
        std::string lexeme;
    };

    using Storage = std::variant<std::nullptr_t,
                                 bool,
                                 NumberStorage,
                                 std::string,
                                 Array,
                                 Object>;

    explicit JsonValue(Storage storage);

    Storage mStorage;
};

Result<JsonValue> ParseJson(std::string_view text);
std::string SerializeJson(const JsonValue& value);

}  // namespace alaitake::api::serialization
