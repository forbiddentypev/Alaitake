#pragma once

#include "Core/Numerical/DataType.h"
#include "Core/Numerical/TensorShape.h"
#include "Core/Result.h"

#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

namespace alaitake {

// Owns a contiguous row-major tensor buffer. Copying a tensor duplicates its
// storage; moving transfers ownership of the storage.
class Tensor {
public:
    using Storage = std::variant<
        std::vector<float>,
        std::vector<double>,
        std::vector<std::int32_t>,
        std::vector<std::int64_t>,
        std::vector<std::uint8_t>>;

    Tensor(const Tensor&) = default;
    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(const Tensor&) = default;
    Tensor& operator=(Tensor&&) noexcept = default;
    ~Tensor() = default;

    static Result<Tensor> Zeros(DataType type, const TensorShape& shape);

    DataType Type() const noexcept;
    const TensorShape& Shape() const noexcept;
    std::size_t NumElements() const noexcept;
    bool IsEmpty() const noexcept;
    bool IsContiguous() const noexcept;

    template <typename T>
    bool IsTyped() const noexcept {
        return mType == DataTypeOf<T>();
    }

    // Returns nullptr when T does not match the tensor's data type.
    template <typename T>
    T* Data() noexcept {
        if (!IsTyped<T>()) {
            return nullptr;
        }
        return std::get<std::vector<T>>(mStorage).data();
    }

    template <typename T>
    const T* Data() const noexcept {
        if (!IsTyped<T>()) {
            return nullptr;
        }
        return std::get<std::vector<T>>(mStorage).data();
    }

private:
    Tensor(DataType type, TensorShape shape, Storage storage);

    DataType mType;
    TensorShape mShape;
    Storage mStorage;
};

}  // namespace alaitake
