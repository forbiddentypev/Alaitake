#pragma once

#include "Alaitake/API/Runtime.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace alaitake::api {

struct HttpServerOptions {
    std::string host = "127.0.0.1";
    // Port 0 requests an ephemeral port; Port() reports the bound port.
    std::uint16_t port = 8080U;
    std::size_t maximumRequestBytes = 1024U * 1024U;
    std::size_t maximumHeaderBytes = 32U * 1024U;
    std::size_t workerThreadCount = 4U;
    std::size_t ioTimeoutMilliseconds = 30000U;
};

// Versioned HTTP/1.1 API server over a Runtime. Runtime must outlive the
// server. Connections use Connection: close; streaming endpoints use SSE.
class HttpServer {
public:
    explicit HttpServer(Runtime& runtime, HttpServerOptions options = {});
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;
    HttpServer(HttpServer&&) = delete;
    HttpServer& operator=(HttpServer&&) = delete;

    Error Start();
    void Stop();

    bool IsRunning() const noexcept;
    std::string Host() const;
    std::uint16_t Port() const noexcept;
    std::string BaseUrl() const;

private:
    struct Impl;

    std::unique_ptr<Impl> mImpl;
};

}  // namespace alaitake::api
