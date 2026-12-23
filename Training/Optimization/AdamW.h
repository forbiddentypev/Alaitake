#pragma once

#include "Core/Result.h"
#include "Training/Gradients/ComputationalGraph.h"

#include <cstddef>
#include <vector>

namespace alaitake {

struct AdamWConfig {
    double learningRate = 1.0e-3;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1.0e-8;
    double weightDecay = 0.01;
};

class AdamWOptimizer {
public:
    static Result<AdamWOptimizer> Create(std::vector<Variable> parameters,
                                         const AdamWConfig& config);

    AdamWOptimizer(const AdamWOptimizer&) = delete;
    AdamWOptimizer& operator=(const AdamWOptimizer&) = delete;
    AdamWOptimizer(AdamWOptimizer&&) noexcept = default;
    AdamWOptimizer& operator=(AdamWOptimizer&&) noexcept = default;
    ~AdamWOptimizer() = default;

    Status SetLearningRate(double learningRate);
    Status Step();
    void ZeroGradients();

    const AdamWConfig& Config() const noexcept;
    std::size_t StepCount() const noexcept;

private:
    struct ParameterState {
        Variable Parameter;
        Tensor FirstMoment;
        Tensor SecondMoment;
        std::size_t StepCount = 0;
    };

    AdamWOptimizer(AdamWConfig config, std::vector<ParameterState> states);

    AdamWConfig mConfig;
    std::vector<ParameterState> mStates;
    std::size_t mStepCount = 0;
};

}  // namespace alaitake
