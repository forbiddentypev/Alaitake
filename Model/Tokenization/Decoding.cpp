#include "Model/Tokenization/Decoding.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace alaitake {

Result<std::string> DecodeTokens(const Vocabulary& vocabulary,
                                 const std::vector<TokenId>& ids,
                                 const DecodeOptions& options) {
    std::string output;
    for (const TokenId id : ids) {
        if (!vocabulary.ContainsId(id)) {
            return Result<std::string>::Failure(Status::Failure(
                ErrorCode::NotFound,
                "Token ID " + std::to_string(id) +
                    " is not present in the vocabulary"));
        }
        if (vocabulary.IsSpecialToken(id)) {
            if (options.includeSpecialTokens) {
                Result<std::string_view> token = vocabulary.TokenForId(id);
                if (!token) {
                    return Result<std::string>::Failure(token.Error());
                }
                output.append(token.Value());
            }
            continue;
        }
        Result<std::string_view> token = vocabulary.TokenForId(id);
        if (!token) {
            return Result<std::string>::Failure(token.Error());
        }
        output.append(token.Value());
    }
    return Result<std::string>::Success(std::move(output));
}

}  // namespace alaitake
