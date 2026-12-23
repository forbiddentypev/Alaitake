#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"

#include <cstddef>

namespace alaitake {

// Owns a floating-point model weight tensor.
class Weight {
public:
    static Result<Weight> Create(Tensor values);

    const Tensor& Values() const noexcept;
    Tensor& MutableValues() noexcept;
    const TensorShape& Shape() const noexcept;
    DataType Type() const noexcept;
    std::size_t ParameterCount() const noexcept;

private:
    explicit Weight(Tensor values);

    Tensor mValues;
};

}  // namespace alaitake
