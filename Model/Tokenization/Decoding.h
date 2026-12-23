#pragma once

#include "Core/Result.h"
#include "Model/Tokenization/Vocabulary.h"

#include <string>
#include <vector>

namespace alaitake {

struct DecodeOptions {
    bool includeSpecialTokens = false;
};

// Reconstructs the byte sequence stored in regular tokens. Special tokens are
// skipped unless requested; token IDs outside the vocabulary are errors.
Result<std::string> DecodeTokens(const Vocabulary& vocabulary,
                                 const std::vector<TokenId>& ids,
                                 const DecodeOptions& options = {});

}  // namespace alaitake
