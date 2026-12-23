#pragma once

#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Model/Tokenization/Vocabulary.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace alaitake {

struct SamplingParameters {
    double temperature = 0.0;
    std::size_t topK = 0U;
    double topP = 1.0;
};

// Small deterministic pseudo-random generator used for reproducible sampling.
class SamplingRandom {
public:
    explicit SamplingRandom(std::uint64_t seed) noexcept;

    std::uint64_t Next() noexcept;
    double Uniform01() noexcept;

private:
    std::uint64_t mState;
};

// Selects the next token from one logits row. Greedy selection is used when
// temperature is zero. Ties resolve toward the lower token ID.
Result<TokenId> SelectNextToken(
    const Tensor& logits,
    std::size_t rowOffset,
    std::size_t vocabularySize,
    std::span<const TokenId> candidateTokens,
    const SamplingParameters& parameters,
    SamplingRandom& random);

}  // namespace alaitake
