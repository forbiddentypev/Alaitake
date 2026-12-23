#include "API/HTTP/Transport.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace alaitake::api::http {
namespace {

[[noreturn]] void Fail(const char* operation) {
    throw std::runtime_error(std::string(operation) + ": " + std::strerror(errno));
}

int PollTimeout(std::size_t milliseconds) {
    return static_cast<int>(std::min(milliseconds, static_cast<std::size_t>(INT_MAX)));
}

std::string Lower(std::string text) {
    for (char& c : text) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return text;
}

std::string Trim(std::string_view value) {
    const auto begin = value.find_first_not_of(" \t");
    if (begin == std::string_view::npos) return {};
    const auto end = value.find_last_not_of(" \t");
    return std::string(value.substr(begin, end - begin + 1U));
}

std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> Resolve(
    std::string_view host, std::uint16_t port, bool passive) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = passive ? AI_PASSIVE : 0;
    addrinfo* addresses = nullptr;
    const std::string hostname(host);
    const std::string service = std::to_string(port);
    const int result = getaddrinfo(hostname.empty() ? nullptr : hostname.c_str(),
                                   service.c_str(), &hints, &addresses);
    if (result != 0) throw std::runtime_error(std::string("Address lookup: ") + gai_strerror(result));
    return {addresses, freeaddrinfo};
}

}  // namespace

Socket::Socket(int descriptor) noexcept : mDescriptor(descriptor) {}
Socket::~Socket() { if (mDescriptor >= 0) ::close(mDescriptor); }
Socket::Socket(Socket&& other) noexcept : mDescriptor(std::exchange(other.mDescriptor, -1)) {}
Socket& Socket::operator=(Socket&& other) noexcept {
    if (this != &other) {
        if (mDescriptor >= 0) ::close(mDescriptor);
        mDescriptor = std::exchange(other.mDescriptor, -1);
    }
    return *this;
}
int Socket::Descriptor() const noexcept { return mDescriptor; }
void Socket::Shutdown() const noexcept { if (mDescriptor >= 0) ::shutdown(mDescriptor, SHUT_RDWR); }

bool WaitReadable(const Socket& socket, std::size_t timeoutMs) {
    pollfd descriptor{socket.Descriptor(), POLLIN, 0};
    int result;
    do { result = ::poll(&descriptor, 1, PollTimeout(timeoutMs)); } while (result < 0 && errno == EINTR);
    if (result < 0) Fail("poll");
    return result > 0;
}

void SetTimeout(const Socket& socket, std::size_t timeoutMs) {
    const auto bounded = std::min(timeoutMs, static_cast<std::size_t>(INT_MAX));
    timeval timeout{static_cast<time_t>(bounded / 1000U),
                    static_cast<suseconds_t>((bounded % 1000U) * 1000U)};
    if (::setsockopt(socket.Descriptor(), SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0 ||
        ::setsockopt(socket.Descriptor(), SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) != 0)
        Fail("setsockopt timeout");
}

Socket Connect(std::string_view host, std::uint16_t port, std::size_t timeoutMs) {
    const auto addresses = Resolve(host, port, false);
    for (const addrinfo* address = addresses.get(); address != nullptr; address = address->ai_next) {
        Socket socket(::socket(address->ai_family, address->ai_socktype, address->ai_protocol));
        if (socket.Descriptor() < 0) continue;
        const int flags = ::fcntl(socket.Descriptor(), F_GETFL, 0);
        if (flags < 0 || ::fcntl(socket.Descriptor(), F_SETFL, flags | O_NONBLOCK) < 0) continue;
        int result = ::connect(socket.Descriptor(), address->ai_addr, address->ai_addrlen);
        if (result != 0 && errno == EINPROGRESS) {
            pollfd descriptor{socket.Descriptor(), POLLOUT, 0};
            do { result = ::poll(&descriptor, 1, PollTimeout(timeoutMs)); } while (result < 0 && errno == EINTR);
            int error = 0;
            socklen_t length = sizeof(error);
            if (result <= 0 || ::getsockopt(socket.Descriptor(), SOL_SOCKET, SO_ERROR, &error, &length) != 0 || error != 0)
                continue;
        } else if (result != 0) continue;
        if (::fcntl(socket.Descriptor(), F_SETFL, flags) < 0) continue;
        SetTimeout(socket, timeoutMs);
        return socket;
    }
    throw std::runtime_error("Could not connect to HTTP endpoint");
}

Socket Listen(std::string_view host, std::uint16_t port, std::uint16_t& boundPort) {
    const auto addresses = Resolve(host, port, true);
    for (const addrinfo* address = addresses.get(); address != nullptr; address = address->ai_next) {
        Socket socket(::socket(address->ai_family, address->ai_socktype, address->ai_protocol));
        if (socket.Descriptor() < 0) continue;
        const int reuse = 1;
        ::setsockopt(socket.Descriptor(), SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        if (::bind(socket.Descriptor(), address->ai_addr, address->ai_addrlen) != 0 ||
            ::listen(socket.Descriptor(), SOMAXCONN) != 0) continue;
        sockaddr_storage actual{};
        socklen_t length = sizeof(actual);
        if (::getsockname(socket.Descriptor(), reinterpret_cast<sockaddr*>(&actual), &length) != 0) Fail("getsockname");
        if (actual.ss_family == AF_INET)
            boundPort = ntohs(reinterpret_cast<const sockaddr_in*>(&actual)->sin_port);
        else
            boundPort = ntohs(reinterpret_cast<const sockaddr_in6*>(&actual)->sin6_port);
        return socket;
    }
    Fail("bind HTTP endpoint");
}

Socket Accept(const Socket& listener, std::size_t timeoutMs) {
    Socket socket(::accept(listener.Descriptor(), nullptr, nullptr));
    if (socket.Descriptor() >= 0) SetTimeout(socket, timeoutMs);
    return socket;
}

void Write(const Socket& socket, std::string_view data) {
    while (!data.empty()) {
        const ssize_t count = ::send(socket.Descriptor(), data.data(), data.size(), MSG_NOSIGNAL);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) Fail("send");
        data.remove_prefix(static_cast<std::size_t>(count));
    }
}

std::string ReadSome(const Socket& socket) {
    char buffer[8192];
    ssize_t count;
    do { count = ::recv(socket.Descriptor(), buffer, sizeof(buffer), 0); } while (count < 0 && errno == EINTR);
    if (count < 0) Fail("recv");
    return std::string(buffer, static_cast<std::size_t>(count));
}

MessageHead ReadHead(const Socket& socket, std::size_t maximumHeaderBytes) {
    std::string buffer;
    std::size_t end;
    while ((end = buffer.find("\r\n\r\n")) == std::string::npos) {
        if (buffer.size() >= maximumHeaderBytes) throw std::runtime_error("HTTP headers too large");
        std::string chunk = ReadSome(socket);
        if (chunk.empty()) throw std::runtime_error("Incomplete HTTP headers");
        buffer += chunk;
    }
    if (end + 4U > maximumHeaderBytes) throw std::runtime_error("HTTP headers too large");
    MessageHead head;
    head.remaining = buffer.substr(end + 4U);
    const auto lineEnd = buffer.find("\r\n");
    head.firstLine = buffer.substr(0, lineEnd);
    std::size_t offset = lineEnd + 2U;
    while (offset < end) {
        const auto next = buffer.find("\r\n", offset);
        const auto colon = buffer.find(':', offset);
        if (colon == std::string::npos || colon >= next) throw std::runtime_error("Invalid HTTP header");
        const auto key = Lower(buffer.substr(offset, colon - offset));
        if (!head.headers.emplace(key, Trim(std::string_view(buffer).substr(colon + 1U, next - colon - 1U))).second)
            throw std::runtime_error("Duplicate HTTP header");
        offset = next + 2U;
    }
    if (head.headers.contains("transfer-encoding")) throw std::runtime_error("Transfer encoding is unsupported");
    return head;
}

std::string ReadBody(const Socket& socket, MessageHead& head, std::size_t maximumBytes) {
    std::size_t length = 0;
    const auto field = head.headers.find("content-length");
    if (field != head.headers.end()) {
        const auto& value = field->second;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), length);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
            throw std::runtime_error("Invalid content length");
    }
    if (length > maximumBytes || head.remaining.size() > length) throw std::runtime_error("Invalid HTTP body size");
    std::string body = std::move(head.remaining);
    while (body.size() < length) {
        std::string chunk = ReadSome(socket);
        if (chunk.empty() || chunk.size() > length - body.size()) throw std::runtime_error("Incomplete HTTP body");
        body += chunk;
    }
    return body;
}

std::string ResponseHead(int status, std::string_view contentType, std::size_t length) {
    std::string reason = status == 200 ? "OK" : status == 400 ? "Bad Request" :
        status == 404 ? "Not Found" : status == 409 ? "Conflict" :
        status == 413 ? "Payload Too Large" : "Internal Server Error";
    std::string result = "HTTP/1.1 " + std::to_string(status) + " " + reason +
        "\r\nContent-Type: " + std::string(contentType) +
        "\r\nAlaitake-API-Version: 1.0.0\r\nConnection: close\r\n";
    if (contentType != "text/event-stream") result += "Content-Length: " + std::to_string(length) + "\r\n";
    return result + "\r\n";
}

void WriteResponse(const Socket& socket, int status, std::string_view body) {
    Write(socket, ResponseHead(status, "application/json", body.size()));
    Write(socket, body);
}

std::string RequestHead(std::string_view method, std::string_view path,
                        std::string_view host, std::size_t length, bool stream) {
    return std::string(method) + " " + std::string(path) + " HTTP/1.1\r\nHost: " +
        std::string(host) + "\r\nContent-Type: application/json\r\nAccept: " +
        (stream ? "text/event-stream" : "application/json") +
        "\r\nContent-Length: " + std::to_string(length) + "\r\nConnection: close\r\n\r\n";
}

}  // namespace alaitake::api::http
