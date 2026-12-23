#pragma once

#include "Core/Result.h"

#include <cstddef>
#include <initializer_list>
#include <span>
#include <vector>

namespace alaitake {

// Describes a contiguous row-major tensor layout. Creating a shape validates
// that the element count and strides do not overflow.
class TensorShape {
public:
    static Result<TensorShape> Create(std::span<const std::size_t> dimensions);
    static Result<TensorShape> Create(std::initializer_list<std::size_t> dimensions);

    std::size_t Rank() const noexcept;
    // Throws std::out_of_range when axis is not less than Rank().
    std::size_t Dimension(std::size_t axis) const;
    const std::vector<std::size_t>& Dimensions() const noexcept;
    const std::vector<std::size_t>& Strides() const noexcept;

    std::size_t NumElements() const noexcept;
    bool IsScalar() const noexcept;

    // Converts multi-dimensional indices into a contiguous storage offset.
    Status ComputeOffset(std::span<const std::size_t> indices,
                         std::size_t& offset) const;
    Status ComputeOffset(std::initializer_list<std::size_t> indices,
                         std::size_t& offset) const;

    bool operator==(const TensorShape& other) const noexcept = default;

private:
    TensorShape(std::vector<std::size_t> dimensions,
                std::vector<std::size_t> strides,
                std::size_t numElements);

    std::vector<std::size_t> mDimensions;
    std::vector<std::size_t> mStrides;
    std::size_t mNumElements;
};

}  // namespace alaitake
