#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>

namespace alaitake::api::http {

class Socket {
public:
    explicit Socket(int descriptor = -1) noexcept;
    ~Socket();
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    Socket(Socket&& other) noexcept;
    Socket& operator=(Socket&& other) noexcept;
    int Descriptor() const noexcept;
    void Shutdown() const noexcept;
private:
    int mDescriptor;
};

struct MessageHead {
    std::string firstLine;
    std::map<std::string, std::string, std::less<>> headers;
    std::string remaining;
};

Socket Connect(std::string_view host, std::uint16_t port, std::size_t timeoutMs);
Socket Listen(std::string_view host, std::uint16_t port, std::uint16_t& boundPort);
Socket Accept(const Socket& listener, std::size_t timeoutMs);
bool WaitReadable(const Socket& socket, std::size_t timeoutMs);
void SetTimeout(const Socket& socket, std::size_t timeoutMs);
void Write(const Socket& socket, std::string_view data);
std::string ReadSome(const Socket& socket);
MessageHead ReadHead(const Socket& socket, std::size_t maximumHeaderBytes);
std::string ReadBody(const Socket& socket, MessageHead& head, std::size_t maximumBytes);
std::string ResponseHead(int status, std::string_view contentType,
                         std::size_t length);
void WriteResponse(const Socket& socket, int status, std::string_view body);
std::string RequestHead(std::string_view method, std::string_view path,
                        std::string_view host, std::size_t length, bool stream);

}  // namespace alaitake::api::http
