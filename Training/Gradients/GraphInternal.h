#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Training/Gradients/ComputationalGraph.h"

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace alaitake {

using GradientMap = std::map<GraphNode*, Tensor>;
using BackwardFunction = std::function<Status(const Tensor&, GradientMap&)>;

// Internal graph node shared by the core computational graph and the
// differentiable model and loss operations.
class GraphNode {
public:
    GraphNode(Tensor inputValue, bool requiresGrad);
    GraphNode(Tensor* externalValue, bool requiresGrad);

    const Tensor& Value() const noexcept;
    Tensor& MutableValue() noexcept;
    Status StoreGradient(const Tensor& contribution);

    bool requiresGradient = false;
    std::vector<std::shared_ptr<GraphNode>> inputs;
    BackwardFunction backward;
    std::optional<Tensor> gradient;

private:
    std::optional<Tensor> mOwnedValue;
    Tensor* mExternalValue = nullptr;
};

class AutodiffAccess {
public:
    static Result<Variable> Make(std::shared_ptr<GraphNode> node) {
        return Result<Variable>::Success(Variable(std::move(node)));
    }

    static GraphNode* Node(const Variable& variable) noexcept {
        return variable.mNode.get();
    }

    static std::shared_ptr<GraphNode> SharedNode(const Variable& variable) {
        return variable.mNode;
    }
};

Status AccumulateGraphGradient(GradientMap& gradients,
                               GraphNode* node,
                               const Tensor& contribution);

Result<Variable> MakeOperation(
    Tensor value,
    std::vector<std::shared_ptr<GraphNode>> inputs,
    BackwardFunction backward);

}  // namespace alaitake
