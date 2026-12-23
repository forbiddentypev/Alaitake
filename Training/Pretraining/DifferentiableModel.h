#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Model/AlaitakeModel.h"
#include "Training/Gradients/ComputationalGraph.h"

#include <cstddef>
#include <vector>

namespace alaitake {

// Non-owning differentiable adapter over an AlaitakeModel. Its Variables bind
// directly to the model's owned parameter tensors; the referenced model must
// remain alive and must not be moved while this adapter or its derived
// optimizer state exists.
class DifferentiableModel {
public:
    static Result<DifferentiableModel> Create(AlaitakeModel& model);

    // Returns differentiable logits of shape {batch, sequence, vocabularySize}.
    Result<Variable> Forward(const Tensor& tokenIds) const;

    const std::vector<Variable>& Parameters() const noexcept;
    std::size_t ParameterTensorCount() const noexcept;
    const AlaitakeModel& Model() const noexcept;
    AlaitakeModel& Model() noexcept;

private:
    DifferentiableModel(AlaitakeModel* model,
                        std::vector<Variable> parameters);

    AlaitakeModel* mModel = nullptr;
    std::vector<Variable> mParameters;
};

}  // namespace alaitake
