# 0008 — Public API and SDK

- Status: Accepted
- Date: 2026-12-23
- Development stage: 09

## Context

Applications need a stable boundary for inference without depending on model
implementation headers or the terminal application.

## Decision

- `AlaitakeAPI` owns a public, versioned C++ facade over Runtime sessions.
  Registry access is synchronized and in-flight requests retain their sessions.
- HTTP uses the same facade and a shared JSON contract. Streaming uses SSE
  token, done, and error events. Byte fields preserve byte-level token fragments.
- `AlaitakeSDK` provides local convenience methods and a native HTTP client.
  It contains no inference implementation.
- The HTTP transport uses POSIX sockets and the standard library on the
  project's Linux and Android targets. It supports one HTTP/1.1 request per
  connection. TLS and proxy negotiation are outside this implementation.

## Consequences

Applications can link the SDK or native API through CMake without including
internal headers. The wire contract can evolve additively within version 1.
The server and client share serialization code, and integration tests exercise
actual loopback requests and streaming. Platform validation beyond Linux
x86-64 remains outstanding.
