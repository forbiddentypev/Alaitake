#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"

#include <memory>

namespace alaitake {

class GraphNode;
class AutodiffAccess;

// A differentiable tensor value. Parameter variables are graph leaves whose
// gradients accumulate across backward passes until explicitly zeroed.
class Variable {
public:
    Variable(const Variable&) = default;
    Variable(Variable&&) noexcept = default;
    Variable& operator=(const Variable&) = default;
    Variable& operator=(Variable&&) noexcept = default;
    ~Variable() = default;

    // Mutating a value after graph nodes consume it may invalidate results of
    // a later Backward pass on that graph.
    const Tensor& Value() const noexcept;
    Tensor& MutableValue() noexcept;

    bool RequiresGradient() const noexcept;
    bool HasGradient() const noexcept;
    // Throws std::logic_error when no gradient has been computed.
    const Tensor& Gradient() const;
    // Returns nullptr when no gradient has been computed.
    Tensor* MutableGradient() noexcept;
    Status AccumulateGradient(const Tensor& gradient);
    void ZeroGradient();

    // Reverse-mode differentiation of a scalar output. Gradients accumulate
    // into graph nodes until ZeroGradient is called.
    Status Backward() const;

private:
    friend class AutodiffAccess;
    explicit Variable(std::shared_ptr<GraphNode> node);

    std::shared_ptr<GraphNode> mNode;
};

Result<Variable> CreateParameter(Tensor value);
Result<Variable> CreateConstant(Tensor value);

Result<Variable> Add(const Variable& left, const Variable& right);
Result<Variable> Subtract(const Variable& left, const Variable& right);
Result<Variable> Multiply(const Variable& left, const Variable& right);
Result<Variable> Scale(const Variable& input, double factor);
Result<Variable> MatrixMultiply(const Variable& left, const Variable& right);
Result<Variable> Dot(const Variable& left, const Variable& right);
Result<Variable> Sum(const Variable& input);
Result<Variable> Relu(const Variable& input);

}  // namespace alaitake
