#include "Alaitake/SDK/Client.h"

#include <memory>
#include <string>
#include <utility>

namespace alaitake::sdk {

Client::Client(std::unique_ptr<api::Runtime> runtime) : mRuntime(std::move(runtime)) {}
Client::Client(Client&&) noexcept = default;
Client& Client::operator=(Client&&) noexcept = default;
Client::~Client() = default;

api::Result<Client> Client::Create(api::RuntimeConfiguration configuration) {
    auto runtime = api::Runtime::Create(std::move(configuration));
    if (!runtime) return api::Result<Client>::Failure(runtime.GetError());
    return api::Result<Client>::Success(Client(std::make_unique<api::Runtime>(
        std::move(runtime).Value())));
}

api::Error Client::LoadModel(const api::ModelLoadRequest& r) { return mRuntime->LoadModel(r); }
api::Error Client::UnloadModel(std::string_view id) { return mRuntime->UnloadModel(id); }
api::Error Client::UnloadAll() { return mRuntime->UnloadAll(); }
api::Result<api::ModelInfo> Client::GetModelInfo(std::string_view id) const { return mRuntime->GetModelInfo(id); }
api::Result<std::vector<api::ModelInfo>> Client::ListModels() const { return mRuntime->ListModels(); }
api::Capabilities Client::GetCapabilities() const { return mRuntime->GetCapabilities(); }
api::RuntimeStatus Client::GetStatus() const { return mRuntime->GetStatus(); }

api::Result<api::TokenizeResponse> Client::Tokenize(
    std::string_view text, std::string_view id, bool bos, bool eos) const {
    api::TokenizeRequest request;
    request.modelId = id;
    request.text = text;
    request.addBeginningOfSequence = bos;
    request.addEndOfSequence = eos;
    return mRuntime->Tokenize(request);
}
api::Result<api::DetokenizeResponse> Client::Detokenize(
    const std::vector<api::TokenId>& tokens, std::string_view id, bool special) const {
    return mRuntime->Detokenize({std::string(id), tokens, special});
}
api::Result<api::GenerationResponse> Client::Generate(
    const api::GenerationRequest& r, const api::StreamCallbacks& c) const {
    return mRuntime->Generate(r, c);
}
api::Result<api::ChatCompletionResponse> Client::ChatCompletions(
    const api::ChatCompletionRequest& r, const api::StreamCallbacks& c) const {
    return mRuntime->ChatCompletions(r, c);
}
api::Result<api::GenerationResponse> Client::Complete(
    std::string_view prompt, std::size_t maxNewTokens, std::string_view id) const {
    api::GenerationRequest request;
    request.modelId = id;
    request.prompt = prompt;
    request.parameters.maxNewTokens = maxNewTokens;
    return Generate(request);
}
api::Result<api::ChatCompletionResponse> Client::Chat(
    std::string_view user, std::string_view system, std::size_t maxNewTokens,
    std::string_view id) const {
    api::ChatCompletionRequest request;
    request.modelId = id;
    if (!system.empty()) request.messages.push_back({api::ChatRole::System, std::string(system)});
    request.messages.push_back({api::ChatRole::User, std::string(user)});
    request.parameters.maxNewTokens = maxNewTokens;
    return ChatCompletions(request);
}
const api::Runtime& Client::NativeRuntime() const noexcept { return *mRuntime; }
api::Runtime& Client::NativeRuntime() noexcept { return *mRuntime; }

}  // namespace alaitake::sdk
