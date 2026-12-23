#include "Runtime/Generation/TokenSampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

constexpr std::uint64_t kSplitMixIncrement = 0x9E3779B97F4A7C15ULL;
constexpr double kTwoToMinus53 =
    1.0 / static_cast<double>(1ULL << 53U);

double ReadLogit(std::size_t index,
                 const float* floatData,
                 const double* doubleData) noexcept {
    return doubleData != nullptr ? doubleData[index]
                                 : static_cast<double>(floatData[index]);
}

}  // namespace

SamplingRandom::SamplingRandom(std::uint64_t seed) noexcept
    : mState(seed) {}

std::uint64_t SamplingRandom::Next() noexcept {
    mState += kSplitMixIncrement;
    std::uint64_t value = mState;
    value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31U);
}

double SamplingRandom::Uniform01() noexcept {
    return static_cast<double>(Next() >> 11U) * kTwoToMinus53;
}

Result<TokenId> SelectNextToken(
    const Tensor& logits,
    std::size_t rowOffset,
    std::size_t vocabularySize,
    std::span<const TokenId> candidateTokens,
    const SamplingParameters& parameters,
    SamplingRandom& random) {
    if (!logits.IsTyped<float>() && !logits.IsTyped<double>()) {
        return Result<TokenId>::Failure(Status::Failure(
            ErrorCode::NotSupported,
            "Logits must use Float32 or Float64"));
    }
    if (vocabularySize == 0U || candidateTokens.empty()) {
        return Result<TokenId>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Token sampling requires at least one candidate token"));
    }
    if (rowOffset > logits.NumElements() ||
        vocabularySize > logits.NumElements() - rowOffset) {
        return Result<TokenId>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Logits row lies outside the tensor bounds"));
    }
    if (!std::isfinite(parameters.temperature) ||
        parameters.temperature < 0.0) {
        return Result<TokenId>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Temperature must be finite and non-negative"));
    }
    if (!std::isfinite(parameters.topP) || parameters.topP <= 0.0 ||
        parameters.topP > 1.0) {
        return Result<TokenId>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Top-p must be finite and within (0, 1]"));
    }

    const float* floatData =
        logits.IsTyped<float>() ? logits.Data<float>() : nullptr;
    const double* doubleData =
        logits.IsTyped<double>() ? logits.Data<double>() : nullptr;

    std::vector<std::pair<double, TokenId>> candidates;
    try {
        candidates.reserve(candidateTokens.size());
    } catch (const std::bad_alloc&) {
        return Result<TokenId>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Sampling candidate allocation failed"));
    }
    for (const TokenId token : candidateTokens) {
        if (static_cast<std::size_t>(token) >= vocabularySize) {
            return Result<TokenId>::Failure(Status::Failure(
                ErrorCode::OutOfRange,
                "Candidate token ID is outside the vocabulary"));
        }
        const double value = ReadLogit(
            rowOffset + static_cast<std::size_t>(token),
            floatData, doubleData);
        if (!std::isfinite(value)) {
            return Result<TokenId>::Failure(Status::Failure(
                ErrorCode::InternalError,
                "Logits contain a non-finite value"));
        }
        candidates.emplace_back(value, token);
    }

    const auto rankCandidates = [](const auto& left, const auto& right) {
        if (left.first != right.first) {
            return left.first > right.first;
        }
        return left.second < right.second;
    };

    if (parameters.temperature == 0.0) {
        const auto best = std::min_element(
            candidates.begin(), candidates.end(),
            [](const auto& left, const auto& right) {
                if (left.first != right.first) {
                    return left.first > right.first;
                }
                return left.second < right.second;
            });
        return Result<TokenId>::Success(best->second);
    }

    std::sort(candidates.begin(), candidates.end(), rankCandidates);
    if (parameters.topK != 0U && parameters.topK < candidates.size()) {
        candidates.resize(parameters.topK);
    }

    const double maximum = candidates.front().first;
    std::vector<double> weights;
    try {
        weights.resize(candidates.size());
    } catch (const std::bad_alloc&) {
        return Result<TokenId>::Failure(Status::Failure(
            ErrorCode::OutOfMemory,
            "Sampling weight allocation failed"));
    }
    double weightSum = 0.0;
    for (std::size_t index = 0; index < candidates.size(); ++index) {
        const double weight = std::exp(
            (candidates[index].first - maximum) / parameters.temperature);
        weights[index] = weight;
        weightSum += weight;
    }
    if (!(weightSum > 0.0) || !std::isfinite(weightSum)) {
        return Result<TokenId>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Sampling distribution is invalid"));
    }

    std::size_t keptCount = candidates.size();
    if (parameters.topP < 1.0) {
        const double threshold = parameters.topP * weightSum;
        double cumulative = 0.0;
        keptCount = 0U;
        while (keptCount < weights.size()) {
            cumulative += weights[keptCount];
            ++keptCount;
            if (cumulative >= threshold) {
                break;
            }
        }
    }

    double keptWeightSum = 0.0;
    for (std::size_t index = 0; index < keptCount; ++index) {
        keptWeightSum += weights[index];
    }
    if (!(keptWeightSum > 0.0) || !std::isfinite(keptWeightSum)) {
        return Result<TokenId>::Failure(Status::Failure(
            ErrorCode::InternalError,
            "Sampling distribution is invalid after top-p filtering"));
    }

    double threshold = random.Uniform01() * keptWeightSum;
    for (std::size_t index = 0; index < keptCount; ++index) {
        threshold -= weights[index];
        if (threshold <= 0.0) {
            return Result<TokenId>::Success(candidates[index].second);
        }
    }
    return Result<TokenId>::Success(candidates[keptCount - 1U].second);
}

}  // namespace alaitake
