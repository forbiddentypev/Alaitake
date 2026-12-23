#include "Alaitake/SDK/RemoteClient.h"

#include "API/HTTP/Transport.h"
#include "API/Serialization/Contract.h"

#include <charconv>
#include <exception>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace alaitake::sdk {
namespace {

using namespace api::serialization;
namespace http = api::http;

constexpr std::size_t MaximumResponseBytes = 64U * 1024U * 1024U;
constexpr std::size_t MaximumHeaderBytes = 32U * 1024U;

template <typename T>
api::Result<T> IoFailure(const std::exception& error) {
    return api::Result<T>::Failure(api::Error::Make(api::ErrorCode::IoFailure, error.what()));
}

int StatusCode(const http::MessageHead& head) {
    std::istringstream line(head.firstLine);
    std::string version;
    int status = 0;
    if (!(line >> version >> status) || version != "HTTP/1.1")
        throw std::runtime_error("Invalid HTTP response");
    return status;
}

api::Error ReadError(const JsonValue& json) {
    const auto* object = json.ObjectValue();
    if (object != nullptr) {
        const auto found = object->find("error");
        if (found != object->end()) {
            auto error = Decode<api::Error>(found->second);
            if (error && !error.Value().IsOk()) return error.Value();
        }
    }
    return api::Error::Make(api::ErrorCode::IoFailure, "Invalid HTTP error response");
}

template <typename T>
api::Result<T> ReadResult(const std::string& body, int status) {
    auto json = ParseJson(body);
    if (!json) return api::Result<T>::Failure(json.GetError());
    if (status != 200) return api::Result<T>::Failure(ReadError(json.Value()));
    return Decode<T>(json.Value());
}

}  // namespace

struct RemoteClient::Impl {
    std::string host;
    std::string authority;
    std::string basePath;
    std::uint16_t port = 80;
    std::size_t timeout = 0;

    template <typename T>
    api::Result<T> Request(std::string_view method, std::string path,
                           std::string body = {}) const {
        try {
            auto socket = http::Connect(host, port, timeout);
            http::Write(socket, http::RequestHead(method, basePath + path, authority, body.size(), false));
            http::Write(socket, body);
            auto head = http::ReadHead(socket, MaximumHeaderBytes);
            const int status = StatusCode(head);
            return ReadResult<T>(http::ReadBody(socket, head, MaximumResponseBytes), status);
        } catch (const std::exception& error) {
            return IoFailure<T>(error);
        }
    }

    template <typename T>
    api::Result<T> Stream(std::string path, const JsonValue& request,
                          const api::StreamCallbacks& callbacks) const {
        if (callbacks.cancellation.IsCancelled())
            return api::Result<T>::Failure(api::Error::Make(api::ErrorCode::Cancelled, "Generation was cancelled"));
        try {
            auto socket = http::Connect(host, port, timeout);
            const auto body = SerializeJson(request);
            http::Write(socket, http::RequestHead("POST", basePath + path, authority, body.size(), true));
            http::Write(socket, body);
            auto head = http::ReadHead(socket, MaximumHeaderBytes);
            const int status = StatusCode(head);
            if (status != 200)
                return ReadResult<T>(http::ReadBody(socket, head, MaximumResponseBytes), status);
            const auto type = head.headers.find("content-type");
            if (type == head.headers.end() || type->second != "text/event-stream")
                throw std::runtime_error("Expected SSE response");
            std::string pending = std::move(head.remaining);
            while (true) {
                if (callbacks.cancellation.IsCancelled())
                    return api::Result<T>::Failure(api::Error::Make(api::ErrorCode::Cancelled, "Generation was cancelled"));
                const auto end = pending.find("\n\n");
                if (end == std::string::npos) {
                    if (pending.size() >= MaximumResponseBytes) throw std::runtime_error("SSE event too large");
                    auto chunk = http::ReadSome(socket);
                    if (chunk.empty()) throw std::runtime_error("Incomplete SSE response");
                    pending += chunk;
                    continue;
                }
                const auto frame = pending.substr(0, end);
                pending.erase(0, end + 2U);
                const auto separator = frame.find("\ndata: ");
                if (!frame.starts_with("event: ") || separator == std::string::npos)
                    throw std::runtime_error("Invalid SSE event");
                const auto name = frame.substr(7U, separator - 7U);
                auto json = ParseJson(std::string_view(frame).substr(separator + 7U));
                if (!json) return api::Result<T>::Failure(json.GetError());
                if (name == "token") {
                    auto token = Decode<api::GeneratedToken>(json.Value());
                    if (!token) return api::Result<T>::Failure(token.GetError());
                    if (callbacks.onToken) {
                        const auto error = callbacks.onToken(token.Value());
                        if (!error.IsOk()) return api::Result<T>::Failure(error);
                    }
                } else if (name == "done") return Decode<T>(json.Value());
                else if (name == "error") {
                    auto error = Decode<api::Error>(json.Value());
                    if (!error) return api::Result<T>::Failure(error.GetError());
                    return api::Result<T>::Failure(error.Value());
                } else throw std::runtime_error("Unknown SSE event");
            }
        } catch (const std::exception& error) {
            return IoFailure<T>(error);
        }
    }
};

RemoteClient::RemoteClient(std::unique_ptr<Impl> impl) : mImpl(std::move(impl)) {}
RemoteClient::RemoteClient(RemoteClient&&) noexcept = default;
RemoteClient& RemoteClient::operator=(RemoteClient&&) noexcept = default;
RemoteClient::~RemoteClient() = default;

api::Result<RemoteClient> RemoteClient::Create(RemoteConfiguration configuration) {
    try {
        const std::string& url = configuration.baseUrl;
        if (!url.starts_with("http://") || configuration.timeoutMilliseconds == 0U)
            throw std::invalid_argument("Expected an HTTP URL and positive timeout");
        const auto slash = url.find('/', 7U);
        const auto authority = url.substr(7U, slash == std::string::npos ? slash : slash - 7U);
        if (authority.empty() || authority.find_first_of(" \t\r\n?#@") != std::string::npos)
            throw std::invalid_argument("Invalid HTTP authority");
        auto impl = std::make_unique<Impl>();
        impl->authority = authority;
        impl->timeout = configuration.timeoutMilliseconds;
        std::string port;
        if (authority.front() == '[') {
            const auto close = authority.find(']');
            if (close == std::string::npos) throw std::invalid_argument("Invalid IPv6 address");
            impl->host = authority.substr(1U, close - 1U);
            if (close + 1U < authority.size()) {
                if (authority[close + 1U] != ':') throw std::invalid_argument("Invalid authority");
                port = authority.substr(close + 2U);
                if (port.empty()) throw std::invalid_argument("Empty port");
            }
        } else {
            const auto colon = authority.find(':');
            impl->host = authority.substr(0, colon);
            if (colon != std::string::npos) {
                port = authority.substr(colon + 1U);
                if (port.empty()) throw std::invalid_argument("Empty port");
            }
        }
        if (impl->host.empty()) throw std::invalid_argument("Empty host");
        if (!port.empty()) {
            unsigned int number = 0;
            auto parsed = std::from_chars(port.data(), port.data() + port.size(), number);
            if (parsed.ec != std::errc{} || parsed.ptr != port.data() + port.size() || number == 0U || number > 65535U)
                throw std::invalid_argument("Invalid port");
            impl->port = static_cast<std::uint16_t>(number);
        }
        if (slash != std::string::npos) impl->basePath = url.substr(slash);
        if (impl->basePath.find_first_of(" \t\r\n?#") != std::string::npos)
            throw std::invalid_argument("Invalid base path");
        while (!impl->basePath.empty() && impl->basePath.back() == '/') impl->basePath.pop_back();
        return api::Result<RemoteClient>::Success(RemoteClient(std::move(impl)));
    } catch (const std::invalid_argument& error) {
        return api::Result<RemoteClient>::Failure(api::Error::Make(api::ErrorCode::InvalidArgument, error.what()));
    }
}

api::Result<api::RuntimeStatus> RemoteClient::GetStatus() const { return mImpl->Request<api::RuntimeStatus>("GET", "/v1/health"); }
api::Result<std::vector<api::ModelInfo>> RemoteClient::ListModels() const { return mImpl->Request<std::vector<api::ModelInfo>>("GET", "/v1/models"); }
api::Result<api::ModelInfo> RemoteClient::GetModelInfo(std::string_view id) const {
    if (id.empty() || id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") != std::string_view::npos)
        return api::Result<api::ModelInfo>::Failure(api::Error::Make(api::ErrorCode::InvalidArgument, "Invalid model ID"));
    return mImpl->Request<api::ModelInfo>("GET", "/v1/models/" + std::string(id));
}
api::Result<api::Capabilities> RemoteClient::GetCapabilities() const { return mImpl->Request<api::Capabilities>("GET", "/v1/capabilities"); }
api::Result<api::TokenizeResponse> RemoteClient::Tokenize(const api::TokenizeRequest& r) const {
    return mImpl->Request<api::TokenizeResponse>("POST", "/v1/tokenize", SerializeJson(Encode(r)));
}
api::Result<api::DetokenizeResponse> RemoteClient::Detokenize(const api::DetokenizeRequest& r) const {
    return mImpl->Request<api::DetokenizeResponse>("POST", "/v1/detokenize", SerializeJson(Encode(r)));
}
api::Result<api::GenerationResponse> RemoteClient::Generate(const api::GenerationRequest& r) const {
    return mImpl->Request<api::GenerationResponse>("POST", "/v1/generate", SerializeJson(Encode(r)));
}
api::Result<api::GenerationResponse> RemoteClient::StreamGenerate(const api::GenerationRequest& r, const api::StreamCallbacks& c) const {
    return mImpl->Stream<api::GenerationResponse>("/v1/generate", Encode(r), c);
}
api::Result<api::ChatCompletionResponse> RemoteClient::ChatCompletions(const api::ChatCompletionRequest& r) const {
    return mImpl->Request<api::ChatCompletionResponse>("POST", "/v1/chat/completions", SerializeJson(Encode(r)));
}
api::Result<api::ChatCompletionResponse> RemoteClient::StreamChatCompletions(const api::ChatCompletionRequest& r, const api::StreamCallbacks& c) const {
    return mImpl->Stream<api::ChatCompletionResponse>("/v1/chat/completions", Encode(r), c);
}

}  // namespace alaitake::sdk
