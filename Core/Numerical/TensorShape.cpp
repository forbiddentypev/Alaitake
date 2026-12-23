#include "Core/Numerical/TensorShape.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace alaitake {

Result<TensorShape> TensorShape::Create(std::span<const std::size_t> dimensions) {
    constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();

    std::size_t elementCount = 1;
    for (const std::size_t dimension : dimensions) {
        if (dimension == 0) {
            elementCount = 0;
            continue;
        }
        if (elementCount > kMaxSize / dimension) {
            return Result<TensorShape>::Failure(Status::Failure(
                ErrorCode::OutOfRange, "Tensor shape element count overflows"));
        }
        elementCount *= dimension;
    }

    std::vector<std::size_t> strides(dimensions.size(), 1);
    std::size_t stride = 1;
    for (std::size_t index = dimensions.size(); index > 0; --index) {
        const std::size_t axis = index - 1;
        strides[axis] = stride;

        const std::size_t dimension = dimensions[axis];
        if (dimension != 0 && stride > kMaxSize / dimension) {
            return Result<TensorShape>::Failure(Status::Failure(
                ErrorCode::OutOfRange, "Tensor shape stride overflows"));
        }
        stride *= dimension;
    }

    std::vector<std::size_t> ownedDimensions(dimensions.begin(), dimensions.end());
    return Result<TensorShape>::Success(
        TensorShape(std::move(ownedDimensions), std::move(strides), elementCount));
}

Result<TensorShape> TensorShape::Create(std::initializer_list<std::size_t> dimensions) {
    return Create(std::span<const std::size_t>(dimensions.begin(), dimensions.size()));
}

std::size_t TensorShape::Rank() const noexcept {
    return mDimensions.size();
}

std::size_t TensorShape::Dimension(std::size_t axis) const {
    if (axis >= mDimensions.size()) {
        throw std::out_of_range("TensorShape axis is out of range");
    }
    return mDimensions[axis];
}

const std::vector<std::size_t>& TensorShape::Dimensions() const noexcept {
    return mDimensions;
}

const std::vector<std::size_t>& TensorShape::Strides() const noexcept {
    return mStrides;
}

std::size_t TensorShape::NumElements() const noexcept {
    return mNumElements;
}

bool TensorShape::IsScalar() const noexcept {
    return mDimensions.empty();
}

Status TensorShape::ComputeOffset(std::span<const std::size_t> indices,
                                  std::size_t& offset) const {
    if (indices.size() != mDimensions.size()) {
        return Status::Failure(ErrorCode::InvalidArgument,
                               "Index rank does not match tensor rank");
    }

    std::size_t computedOffset = 0;
    for (std::size_t axis = 0; axis < indices.size(); ++axis) {
        if (indices[axis] >= mDimensions[axis]) {
            return Status::Failure(ErrorCode::OutOfRange,
                                   "Tensor index is out of range");
        }
        computedOffset += indices[axis] * mStrides[axis];
    }

    offset = computedOffset;
    return Status::Ok();
}

Status TensorShape::ComputeOffset(std::initializer_list<std::size_t> indices,
                                  std::size_t& offset) const {
    return ComputeOffset(std::span<const std::size_t>(indices.begin(), indices.size()),
                         offset);
}

TensorShape::TensorShape(std::vector<std::size_t> dimensions,
                         std::vector<std::size_t> strides,
                         std::size_t numElements)
    : mDimensions(std::move(dimensions)),
      mStrides(std::move(strides)),
      mNumElements(numElements) {}

}  // namespace alaitake
