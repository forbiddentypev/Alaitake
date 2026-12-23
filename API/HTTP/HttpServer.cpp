#include "Alaitake/API/HttpServer.h"

#include "API/HTTP/Transport.h"
#include "API/Serialization/Contract.h"

#include <atomic>
#include <exception>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <sys/socket.h>

namespace alaitake::api {
namespace {

using namespace serialization;

int HttpStatus(ErrorCode code) {
    switch (code) {
        case ErrorCode::InvalidArgument:
        case ErrorCode::OutOfRange: return 400;
        case ErrorCode::NotFound: return 404;
        case ErrorCode::Conflict: return 409;
        default: return 500;
    }
}

void SendError(const http::Socket& socket, const Error& error) {
    http::WriteResponse(socket, HttpStatus(error.code),
        SerializeJson(JsonValue::MakeObject({{"error", Encode(error)}})));
}

template <typename T>
void SendResult(const http::Socket& socket, const Result<T>& result) {
    if (!result) {
        SendError(socket, result.GetError());
        return;
    }
    http::WriteResponse(socket, 200, SerializeJson(Encode(result.Value())));
}

template <typename T, typename F>
void HandlePost(const http::Socket& socket, const JsonValue& json, F function) {
    auto request = Decode<T>(json);
    if (!request) {
        SendError(socket, request.GetError());
        return;
    }
    SendResult(socket, function(request.Value()));
}

void Event(const http::Socket& socket, std::string_view name, const JsonValue& data) {
    http::Write(socket, "event: " + std::string(name) + "\ndata: " + SerializeJson(data) + "\n\n");
}

template <typename T, typename F>
void HandleGeneration(const http::Socket& socket, const JsonValue& json,
                      bool streaming, F function) {
    auto request = Decode<T>(json);
    if (!request) {
        SendError(socket, request.GetError());
        return;
    }
    if (!streaming) {
        SendResult(socket, function(request.Value(), StreamCallbacks{}));
        return;
    }
    bool started = false;
    StreamCallbacks callbacks;
    auto start = [&] {
        if (!started) {
            http::Write(socket, http::ResponseHead(200, "text/event-stream", 0));
            started = true;
        }
    };
    callbacks.onToken = [&](const GeneratedToken& token) {
        start();
        Event(socket, "token", Encode(token));
        return Error::Ok();
    };
    const auto result = function(request.Value(), callbacks);
    if (!result) {
        if (!started) SendError(socket, result.GetError());
        else Event(socket, "error", Encode(result.GetError()));
        return;
    }
    start();
    Event(socket, "done", Encode(result.Value()));
}

void Dispatch(Runtime& runtime, const HttpServerOptions& options, const http::Socket& socket) {
    auto head = http::ReadHead(socket, options.maximumHeaderBytes);
    std::istringstream first(head.firstLine);
    std::string method, path, version, extra;
    if (!(first >> method >> path >> version) || (first >> extra) || version != "HTTP/1.1") {
        SendError(socket, Error::Make(ErrorCode::InvalidArgument, "Invalid HTTP request line"));
        return;
    }
    const std::string body = http::ReadBody(socket, head, options.maximumRequestBytes);
    if (method == "GET") {
        if (path == "/v1/health") {
            http::WriteResponse(socket, 200, SerializeJson(Encode(runtime.GetStatus())));
        } else if (path == "/v1/capabilities") {
            http::WriteResponse(socket, 200, SerializeJson(Encode(runtime.GetCapabilities())));
        } else if (path == "/v1/models") {
            SendResult(socket, runtime.ListModels());
        } else if (path.starts_with("/v1/models/") && path.size() > 11U) {
            SendResult(socket, runtime.GetModelInfo(path.substr(11U)));
        } else {
            SendError(socket, Error::Make(ErrorCode::NotFound, "Endpoint not found"));
        }
        return;
    }
    if (method != "POST") {
        SendError(socket, Error::Make(ErrorCode::NotFound, "Endpoint not found"));
        return;
    }
    auto json = ParseJson(body);
    if (!json) {
        SendError(socket, json.GetError());
        return;
    }
    const auto accept = head.headers.find("accept");
    const bool streaming = accept != head.headers.end() && accept->second == "text/event-stream";
    if (path == "/v1/tokenize") {
        HandlePost<TokenizeRequest>(socket, json.Value(), [&](const auto& r) { return runtime.Tokenize(r); });
    } else if (path == "/v1/detokenize") {
        HandlePost<DetokenizeRequest>(socket, json.Value(), [&](const auto& r) { return runtime.Detokenize(r); });
    } else if (path == "/v1/generate") {
        HandleGeneration<GenerationRequest>(socket, json.Value(), streaming,
            [&](const auto& r, const auto& callbacks) { return runtime.Generate(r, callbacks); });
    } else if (path == "/v1/chat/completions") {
        HandleGeneration<ChatCompletionRequest>(socket, json.Value(), streaming,
            [&](const auto& r, const auto& callbacks) { return runtime.ChatCompletions(r, callbacks); });
    } else {
        SendError(socket, Error::Make(ErrorCode::NotFound, "Endpoint not found"));
    }
}

}  // namespace

struct HttpServer::Impl {
    Runtime& runtime;
    HttpServerOptions options;
    mutable std::mutex lifecycle;
    std::mutex acceptMutex;
    std::mutex activeMutex;
    std::set<int> active;
    std::atomic_bool running{false};
    http::Socket listener;
    std::uint16_t boundPort = 0;
    std::vector<std::thread> workers;

    Impl(Runtime& r, HttpServerOptions o) : runtime(r), options(std::move(o)) {}

    void Work() noexcept {
        while (running.load()) {
            try {
                http::Socket connection;
                {
                    std::lock_guard<std::mutex> lock(acceptMutex);
                    if (!running.load() || !http::WaitReadable(listener, 100U)) continue;
                    connection = http::Accept(listener, options.ioTimeoutMilliseconds);
                }
                if (connection.Descriptor() < 0) continue;
                {
                    std::lock_guard<std::mutex> lock(activeMutex);
                    if (!running.load()) continue;
                    active.insert(connection.Descriptor());
                }
                try {
                    Dispatch(runtime, options, connection);
                } catch (const std::exception& error) {
                    try {
                        SendError(connection, Error::Make(ErrorCode::InvalidArgument, error.what()));
                    } catch (...) {}
                } catch (...) {}
                {
                    std::lock_guard<std::mutex> lock(activeMutex);
                    active.erase(connection.Descriptor());
                }
            } catch (...) {
                if (!running.load()) return;
            }
        }
    }

    void StopLocked() {
        running.store(false);
        listener.Shutdown();
        {
            std::lock_guard<std::mutex> lock(activeMutex);
            for (const int descriptor : active) ::shutdown(descriptor, SHUT_RDWR);
        }
        for (auto& worker : workers) if (worker.joinable()) worker.join();
        workers.clear();
        listener = http::Socket{};
        boundPort = 0;
    }
};

HttpServer::HttpServer(Runtime& runtime, HttpServerOptions options)
    : mImpl(std::make_unique<Impl>(runtime, std::move(options))) {}
HttpServer::~HttpServer() { Stop(); }

Error HttpServer::Start() {
    std::lock_guard<std::mutex> lock(mImpl->lifecycle);
    if (mImpl->running.load()) return Error::Make(ErrorCode::Conflict, "Server is already running");
    const auto& o = mImpl->options;
    if (o.host.empty() || o.workerThreadCount == 0U || o.maximumHeaderBytes == 0U ||
        o.maximumRequestBytes == 0U || o.ioTimeoutMilliseconds == 0U)
        return Error::Make(ErrorCode::InvalidArgument, "Invalid HTTP server options");
    try {
        mImpl->listener = http::Listen(o.host, o.port, mImpl->boundPort);
        mImpl->running.store(true);
        for (std::size_t i = 0; i < o.workerThreadCount; ++i)
            mImpl->workers.emplace_back([this] { mImpl->Work(); });
        return Error::Ok();
    } catch (const std::exception& error) {
        mImpl->StopLocked();
        return Error::Make(ErrorCode::IoFailure, error.what());
    }
}

void HttpServer::Stop() {
    std::lock_guard<std::mutex> lock(mImpl->lifecycle);
    mImpl->StopLocked();
}
bool HttpServer::IsRunning() const noexcept { return mImpl->running.load(); }
std::string HttpServer::Host() const { return mImpl->options.host; }
std::uint16_t HttpServer::Port() const noexcept {
    std::lock_guard<std::mutex> lock(mImpl->lifecycle);
    return mImpl->boundPort;
}
std::string HttpServer::BaseUrl() const {
    const auto host = Host();
    return "http://" + (host.find(':') == std::string::npos ? host : "[" + host + "]") +
           ":" + std::to_string(Port());
}

}  // namespace alaitake::api
