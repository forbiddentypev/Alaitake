# Public API and SDK

Stage 09 exposes the inference Runtime through `AlaitakeAPI` and the C++
convenience library `AlaitakeSDK`. Consumers include headers under
`Alaitake/API/` or `Alaitake/SDK/` and link the corresponding CMake target.
The public headers do not require Model, Training, or internal Runtime headers.

## Native use

```cpp
#include <Alaitake/SDK/Client.h>

auto created = alaitake::sdk::Client::Create();
if (!created) return 1;
auto client = std::move(created).Value();
alaitake::api::ModelLoadRequest load;
load.modelId = "my-model";
load.checkpointPath = "model.ckpt";
load.tokenizerPath = "tokenizer.ala";
if (!client.LoadModel(load)) return 1;
auto completion = client.Complete("One morning, ", 24, "my-model");
if (!completion) return 1;
```

The underlying `api::Runtime` owns loaded sessions. A failed load leaves
existing sessions intact. Explicit IDs may contain ASCII letters, digits,
periods, underscores and hyphens, up to 128 characters. An omitted ID is
derived from the checkpoint filename. Requests without an ID select the sole
loaded model. An explicit replacement requires `replaceExisting`. Unloading
removes the registry entry; in-flight calls retain their session until they
finish. Runtime operations may be called concurrently. Moving or destroying a
Runtime while calls are active is unsupported.

Generation and chat accept an optional token callback and shared cancellation
token. Callbacks run synchronously in the calling thread, in token order.
Returning an error stops generation and propagates that error. Cancellation is
checked before generation and between generated tokens. Chat accepts an
optional initial system message followed by alternating user and assistant
messages, ending with a user message. It formats plain role-prefixed text for
the continuation model. This formatting does not imply instruction tuning.

`Result<T>` carries a value or an `Error`. Check the result before accessing
`Value()` or `GetError()`. Error codes have stable lowercase wire names.
Memory and generation limits are configured per Runtime or per model load.

## HTTP

Construct `api::HttpServer` with a Runtime that outlives the server, then call
`Start()` and `Stop()`. The default address is 127.0.0.1:8080. Port zero
selects an available port reported by `Port()` and `BaseUrl()`. Models are
loaded through the native API before serving. The server implements HTTP/1.1
with one request per connection and JSON bodies with Content-Length.

| Method | Path | Body |
| --- | --- | --- |
| GET | /v1/health | none |
| GET | /v1/models | none |
| GET | /v1/models/{model_id} | none |
| GET | /v1/capabilities | none |
| POST | /v1/tokenize | model_id, text, optional tokenization flags |
| POST | /v1/detokenize | model_id, tokens, optional include_special_tokens |
| POST | /v1/generate | model_id, prompt, optional parameters |
| POST | /v1/chat/completions | model_id, messages, optional parameters |

A chat message has `role` and `content` fields. Generation parameters use
`max_new_tokens`, `temperature`, `top_k`, `top_p`, `seed`,
`stop_on_end_of_sequence`, `allow_special_tokens`, `stop_token_ids`, and
`context_overflow` (`reject` or `truncate`). Omitted parameters use native
defaults. Responses use snake_case fields corresponding to the public types.
The models collection is a JSON array. Errors use
`{"error":{"code":"not_found","message":"..."}}` with an appropriate HTTP
status. The response header `Alaitake-API-Version` reports the API version.

For generation and chat, send `Accept: text/event-stream` to receive SSE
frames. Each frame has an `event` and a JSON `data` line. `token` carries
model_id, index, token_id, text and text_bytes_hex. `done` carries the
complete normal response. An `error` frame terminates a stream after headers
have been sent. Errors before streaming starts use the regular JSON error
response. Byte-level tokens may split UTF-8 sequences. The hexadecimal fields
preserve exact bytes for tokens and generated text, including incomplete UTF-8
fragments. The SDK restores these fields when available.

The SDK HTTP client supports plain HTTP endpoints and SSE. It does not
implement TLS, authentication, or HTTP proxy negotiation. The server provides
plain HTTP on the configured address.

## Examples

```bash
./build/bin/SdkExample local model.ckpt tokenizer.ala "One morning, "
./build/bin/SdkExample serve model.ckpt tokenizer.ala
./build/bin/SdkExample remote http://127.0.0.1:8080 "One morning, "
```

The serve example waits for Enter to stop. Run the remote example in a second
terminal while the server is running.

The example also builds as an independent CMake project using only the SDK
target and public headers:

```bash
cmake -S SDK/Examples -B build-sdk-example
cmake --build build-sdk-example --target ExternalSdkExample -j
```

## Compatibility

Native API version constants live in `Alaitake/API/Version.h`. HTTP paths
include the major version. Additive fields and capabilities may be introduced
within a major version; consumers should ignore unknown fields. Incompatible
wire changes require a new major version. C++ consumers should rebuild against
the matching library version because the C++ ABI is not guaranteed across
compilers or releases.

`ApiTests` exercises the public lifecycle, generation, streaming, JSON
round-trips, and an HTTP loopback client/server using a small generated
checkpoint. The HTTP test requires permission to bind a loopback port.
