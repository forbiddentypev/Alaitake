#pragma once

#include "Alaitake/API/Result.h"
#include "Alaitake/API/Runtime.h"
#include "Alaitake/API/Streaming.h"
#include "Alaitake/API/Types.h"

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

namespace alaitake::sdk {

// Convenience facade over the official native Runtime API for external C++
// applications. It adds no model or generation logic of its own.
class Client {
public:
    static api::Result<Client> Create(api::RuntimeConfiguration configuration = {});

    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;
    Client(Client&&) noexcept;
    Client& operator=(Client&&) noexcept;
    ~Client();

    api::Error LoadModel(const api::ModelLoadRequest& request);
    api::Error UnloadModel(std::string_view modelId);
    api::Error UnloadAll();

    api::Result<api::ModelInfo> GetModelInfo(std::string_view modelId = {}) const;
    api::Result<std::vector<api::ModelInfo>> ListModels() const;
    api::Capabilities GetCapabilities() const;
    api::RuntimeStatus GetStatus() const;

    api::Result<api::TokenizeResponse> Tokenize(
        std::string_view text,
        std::string_view modelId = {},
        bool addBeginningOfSequence = false,
        bool addEndOfSequence = false) const;
    api::Result<api::DetokenizeResponse> Detokenize(
        const std::vector<api::TokenId>& tokens,
        std::string_view modelId = {},
        bool includeSpecialTokens = false) const;

    api::Result<api::GenerationResponse> Generate(
        const api::GenerationRequest& request,
        const api::StreamCallbacks& callbacks = {}) const;
    api::Result<api::ChatCompletionResponse> ChatCompletions(
        const api::ChatCompletionRequest& request,
        const api::StreamCallbacks& callbacks = {}) const;

    // Greedy text continuation with the default generation parameters.
    api::Result<api::GenerationResponse> Complete(
        std::string_view prompt,
        std::size_t maxNewTokens = 40U,
        std::string_view modelId = {}) const;

    // Single-turn user request, optionally preceded by a system message.
    api::Result<api::ChatCompletionResponse> Chat(
        std::string_view userMessage,
        std::string_view systemMessage = {},
        std::size_t maxNewTokens = 64U,
        std::string_view modelId = {}) const;

    const api::Runtime& NativeRuntime() const noexcept;
    api::Runtime& NativeRuntime() noexcept;

private:
    explicit Client(std::unique_ptr<api::Runtime> runtime);

    std::unique_ptr<api::Runtime> mRuntime;
};

}  // namespace alaitake::sdk
