#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"

#include <cstddef>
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
    Tensor* MutableGradient() const noexcept;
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
// Binds a parameter leaf to storage owned by another subsystem, such as an
// AlaitakeModel parameter tensor. The referenced tensor must outlive every
// Variable and graph node using it, and must not be replaced or moved while
// those nodes exist.
Result<Variable> BindParameter(Tensor& value);
Result<Variable> CreateConstant(Tensor value);

Result<Variable> Add(const Variable& left, const Variable& right);
Result<Variable> Subtract(const Variable& left, const Variable& right);
Result<Variable> Multiply(const Variable& left, const Variable& right);
Result<Variable> Scale(const Variable& input, double factor);
Result<Variable> MatrixMultiply(const Variable& left, const Variable& right);
Result<Variable> Dot(const Variable& left, const Variable& right);
Result<Variable> Sum(const Variable& input);
Result<Variable> Relu(const Variable& input);
Result<Variable> Gelu(const Variable& input);

// Model-oriented differentiable operations used by the training pipeline.
Result<Variable> EmbeddingLookup(const Variable& table,
                                 const Tensor& tokenIds);
Result<Variable> AddPositional(const Variable& tokenEmbeddings,
                               const Variable& positionalTable);
Result<Variable> Linear(const Variable& input,
                        const Variable& weight,
                        const Variable& bias);
Result<Variable> LayerNorm(const Variable& input,
                           const Variable& scale,
                           const Variable& offset,
                           double epsilon);
Result<Variable> CausalSelfAttention(const Variable& query,
                                     const Variable& key,
                                     const Variable& value,
                                     std::size_t headCount);

}  // namespace alaitake
