#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"

#include <cstddef>

namespace alaitake {

// Owns a one-dimensional floating-point model bias tensor.
class Bias {
public:
    static Result<Bias> Create(Tensor values);

    const Tensor& Values() const noexcept;
    Tensor& MutableValues() noexcept;
    const TensorShape& Shape() const noexcept;
    DataType Type() const noexcept;
    std::size_t ParameterCount() const noexcept;

private:
    explicit Bias(Tensor values);

    Tensor mValues;
};

}  // namespace alaitake
