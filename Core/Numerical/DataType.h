#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace alaitake {

enum class DataType : int {
    Float32 = 0,
    Float64,
    Int32,
    Int64,
    UInt8,
};

std::size_t DataTypeSize(DataType type) noexcept;
std::string_view ToString(DataType type) noexcept;

template <typename T>
struct DataTypeTraits;

template <>
struct DataTypeTraits<float> {
    static constexpr DataType Value = DataType::Float32;
};

template <>
struct DataTypeTraits<double> {
    static constexpr DataType Value = DataType::Float64;
};

template <>
struct DataTypeTraits<std::int32_t> {
    static constexpr DataType Value = DataType::Int32;
};

template <>
struct DataTypeTraits<std::int64_t> {
    static constexpr DataType Value = DataType::Int64;
};

template <>
struct DataTypeTraits<std::uint8_t> {
    static constexpr DataType Value = DataType::UInt8;
};

template <typename T>
constexpr DataType DataTypeOf() noexcept {
    return DataTypeTraits<T>::Value;
}

inline constexpr bool IsFloatingDataType(DataType type) noexcept {
    return type == DataType::Float32 || type == DataType::Float64;
}

}  // namespace alaitake
