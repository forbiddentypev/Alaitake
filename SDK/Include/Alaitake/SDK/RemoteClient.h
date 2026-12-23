#pragma once

#include "Alaitake/API/Result.h"
#include "Alaitake/API/Streaming.h"
#include "Alaitake/API/Types.h"

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace alaitake::sdk {

struct RemoteConfiguration {
    // Native HTTP endpoints only: http://host[:port][/base-path].
    std::string baseUrl = "http://127.0.0.1:8080";
    std::size_t timeoutMilliseconds = 30000U;
};

// Native C++ client for the versioned Alaitake HTTP API. It supports normal
// JSON responses and SSE streaming responses.
class RemoteClient {
public:
    static api::Result<RemoteClient> Create(
        RemoteConfiguration configuration = {});

    RemoteClient(const RemoteClient&) = delete;
    RemoteClient& operator=(const RemoteClient&) = delete;
    RemoteClient(RemoteClient&&) noexcept;
    RemoteClient& operator=(RemoteClient&&) noexcept;
    ~RemoteClient();

    api::Result<api::RuntimeStatus> GetStatus() const;
    api::Result<std::vector<api::ModelInfo>> ListModels() const;
    api::Result<api::ModelInfo> GetModelInfo(std::string_view modelId) const;
    api::Result<api::Capabilities> GetCapabilities() const;

    api::Result<api::TokenizeResponse> Tokenize(
        const api::TokenizeRequest& request) const;
    api::Result<api::DetokenizeResponse> Detokenize(
        const api::DetokenizeRequest& request) const;

    api::Result<api::GenerationResponse> Generate(
        const api::GenerationRequest& request) const;
    api::Result<api::GenerationResponse> StreamGenerate(
        const api::GenerationRequest& request,
        const api::StreamCallbacks& callbacks = {}) const;

    api::Result<api::ChatCompletionResponse> ChatCompletions(
        const api::ChatCompletionRequest& request) const;
    api::Result<api::ChatCompletionResponse> StreamChatCompletions(
        const api::ChatCompletionRequest& request,
        const api::StreamCallbacks& callbacks = {}) const;

private:
    struct Impl;

    explicit RemoteClient(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> mImpl;
};

}  // namespace alaitake::sdk
