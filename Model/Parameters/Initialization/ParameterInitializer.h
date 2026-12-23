#pragma once

#include "Core/Numerical/DataType.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Numerical/TensorShape.h"
#include "Core/Result.h"
#include "Model/Parameters/Biases/Bias.h"
#include "Model/Parameters/Weights/Weight.h"

#include <cstdint>

namespace alaitake {

// Deterministic random parameter initialization using an explicit seed.
class ParameterInitializer {
public:
    explicit ParameterInitializer(std::uint64_t seed);

    Result<Weight> CreateNormalWeight(const TensorShape& shape,
                                      double standardDeviation,
                                      DataType dataType);
    Result<Weight> CreateOnesWeight(const TensorShape& shape,
                                    DataType dataType);
    Result<Bias> CreateZeroBias(const TensorShape& shape, DataType dataType);

private:
    std::uint64_t NextUInt64() noexcept;
    double NextNormal();

    std::uint64_t mState = 0;
    bool mHasSpareNormal = false;
    double mSpareNormal = 0.0;
};

}  // namespace alaitake
