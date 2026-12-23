#pragma once

#include "Alaitake/API/Result.h"
#include "Alaitake/API/Streaming.h"
#include "Alaitake/API/Types.h"

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace alaitake::api {

// Thread-safe owner of independently loaded inference sessions and the official
// native API boundary. It never exposes internal Model or Runtime classes.
class Runtime {
public:
    static Result<Runtime> Create(RuntimeConfiguration configuration = {});

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    Runtime(Runtime&&) noexcept;
    Runtime& operator=(Runtime&&) noexcept;
    ~Runtime();

    // Loads and registers one model. Loading happens before taking ownership of
    // the registry lock; failures leave existing models unchanged.
    Error LoadModel(const ModelLoadRequest& request);
    Error UnloadModel(std::string_view modelId);
    Error UnloadAll();

    // Empty modelId selects the sole loaded model when exactly one exists.
    Result<ModelInfo> GetModelInfo(std::string_view modelId = {}) const;
    Result<std::vector<ModelInfo>> ListModels() const;

    Capabilities GetCapabilities() const;
    RuntimeStatus GetStatus() const;

    Result<TokenizeResponse> Tokenize(const TokenizeRequest& request) const;
    Result<DetokenizeResponse> Detokenize(
        const DetokenizeRequest& request) const;

    Result<GenerationResponse> Generate(
        const GenerationRequest& request,
        const StreamCallbacks& callbacks = {}) const;

    Result<ChatCompletionResponse> ChatCompletions(
        const ChatCompletionRequest& request,
        const StreamCallbacks& callbacks = {}) const;

private:
    struct Impl;

    explicit Runtime(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> mImpl;
};

}  // namespace alaitake::api
