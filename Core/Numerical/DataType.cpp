#include "Core/Numerical/DataType.h"

namespace alaitake {

std::size_t DataTypeSize(DataType type) noexcept {
    switch (type) {
        case DataType::Float32:
            return sizeof(float);
        case DataType::Float64:
            return sizeof(double);
        case DataType::Int32:
            return sizeof(std::int32_t);
        case DataType::Int64:
            return sizeof(std::int64_t);
        case DataType::UInt8:
            return sizeof(std::uint8_t);
    }
    return 0;
}

std::string_view ToString(DataType type) noexcept {
    switch (type) {
        case DataType::Float32:
            return "Float32";
        case DataType::Float64:
            return "Float64";
        case DataType::Int32:
            return "Int32";
        case DataType::Int64:
            return "Int64";
        case DataType::UInt8:
            return "UInt8";
    }
    return "Unknown";
}

}  // namespace alaitake
