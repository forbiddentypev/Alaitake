#pragma once

#include "API/Serialization/Json.h"
#include "Alaitake/API/Runtime.h"

namespace alaitake::api::serialization {

// Wire representations shared by the HTTP server and SDK.
JsonValue Encode(const Error& value);
JsonValue Encode(const RuntimeStatus& value);
JsonValue Encode(const ModelInfo& value);
JsonValue Encode(const std::vector<ModelInfo>& value);
JsonValue Encode(const Capabilities& value);
JsonValue Encode(const TokenizeRequest& value);
JsonValue Encode(const TokenizeResponse& value);
JsonValue Encode(const DetokenizeRequest& value);
JsonValue Encode(const DetokenizeResponse& value);
JsonValue Encode(const GenerationRequest& value);
JsonValue Encode(const GenerationResponse& value);
JsonValue Encode(const ChatCompletionRequest& value);
JsonValue Encode(const ChatCompletionResponse& value);
JsonValue Encode(const GeneratedToken& value);

template <typename T>
Result<T> Decode(const JsonValue& value);

template <> Result<RuntimeStatus> Decode(const JsonValue&);
template <> Result<ModelInfo> Decode(const JsonValue&);
template <> Result<std::vector<ModelInfo>> Decode(const JsonValue&);
template <> Result<Capabilities> Decode(const JsonValue&);
template <> Result<TokenizeRequest> Decode(const JsonValue&);
template <> Result<TokenizeResponse> Decode(const JsonValue&);
template <> Result<DetokenizeRequest> Decode(const JsonValue&);
template <> Result<DetokenizeResponse> Decode(const JsonValue&);
template <> Result<GenerationRequest> Decode(const JsonValue&);
template <> Result<GenerationResponse> Decode(const JsonValue&);
template <> Result<ChatCompletionRequest> Decode(const JsonValue&);
template <> Result<ChatCompletionResponse> Decode(const JsonValue&);
template <> Result<GeneratedToken> Decode(const JsonValue&);
template <> Result<Error> Decode(const JsonValue&);

}  // namespace alaitake::api::serialization
