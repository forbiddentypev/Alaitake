#include "API/Serialization/Contract.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace alaitake::api::serialization {
namespace {

using J = JsonValue;
using O = J::Object;
using A = J::Array;

J S(std::string value) { return J::MakeString(std::move(value)); }
J U(std::uint64_t value) { return J::MakeUnsigned(value); }
J B(bool value) { return J::MakeBoolean(value); }
J Obj(O value) { return J::MakeObject(std::move(value)); }

const J* Field(const J& value, const char* key) {
    const O* object = value.ObjectValue();
    if (object == nullptr) throw std::invalid_argument("Expected object");
    const auto found = object->find(key);
    return found == object->end() ? nullptr : &found->second;
}

const J& Required(const J& value, const char* key) {
    const J* field = Field(value, key);
    if (field == nullptr) throw std::invalid_argument(std::string("Missing ") + key);
    return *field;
}

std::string String(const J& value) {
    const auto* text = value.StringValue();
    if (text == nullptr) throw std::invalid_argument("Expected string");
    return *text;
}

std::uint64_t Unsigned(const J& value) {
    std::uint64_t result = 0;
    if (!value.UnsignedValue(result)) throw std::invalid_argument("Expected unsigned integer");
    return result;
}

std::size_t Size(const J& value) {
    const auto result = Unsigned(value);
    if (result > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("Integer out of range");
    return static_cast<std::size_t>(result);
}

TokenId Token(const J& value) {
    const auto result = Unsigned(value);
    if (result > std::numeric_limits<TokenId>::max())
        throw std::invalid_argument("Token out of range");
    return static_cast<TokenId>(result);
}

bool Boolean(const J& value) {
    bool result = false;
    if (!value.BooleanValue(result)) throw std::invalid_argument("Expected boolean");
    return result;
}

double Number(const J& value) {
    double result = 0;
    if (!value.NumberValue(result)) throw std::invalid_argument("Expected number");
    return result;
}

const A& Array(const J& value) {
    const A* array = value.ArrayValue();
    if (array == nullptr) throw std::invalid_argument("Expected array");
    return *array;
}

template <typename T, typename F>
void Read(const J& value, const char* key, T& destination, F convert) {
    if (const J* field = Field(value, key)) destination = convert(*field);
}

template <typename T, typename F>
Result<T> Parse(const J& value, F function) {
    try {
        return Result<T>::Success(function(value));
    } catch (const std::invalid_argument& error) {
        return Result<T>::Failure(Error::Make(ErrorCode::InvalidArgument, error.what()));
    }
}

J Tokens(const std::vector<TokenId>& tokens) {
    A result;
    for (auto token : tokens) result.push_back(U(token));
    return J::MakeArray(std::move(result));
}

std::vector<TokenId> ReadTokens(const J& value) {
    std::vector<TokenId> result;
    for (const J& token : Array(value)) result.push_back(Token(token));
    return result;
}

J Parameters(const GenerationParameters& p) {
    return Obj({{"max_new_tokens", U(p.maxNewTokens)}, {"temperature", J::MakeNumber(p.temperature)},
        {"top_k", U(p.topK)}, {"top_p", J::MakeNumber(p.topP)}, {"seed", U(p.seed)},
        {"stop_on_end_of_sequence", B(p.stopOnEndOfSequence)},
        {"allow_special_tokens", B(p.allowSpecialTokens)}, {"stop_token_ids", Tokens(p.stopTokenIds)},
        {"context_overflow", S(std::string(ToString(p.contextOverflow)))}});
}

GenerationParameters ReadParameters(const J& value) {
    GenerationParameters p;
    Read(value, "max_new_tokens", p.maxNewTokens, Size);
    Read(value, "temperature", p.temperature, Number);
    Read(value, "top_k", p.topK, Size);
    Read(value, "top_p", p.topP, Number);
    Read(value, "seed", p.seed, Unsigned);
    Read(value, "stop_on_end_of_sequence", p.stopOnEndOfSequence, Boolean);
    Read(value, "allow_special_tokens", p.allowSpecialTokens, Boolean);
    Read(value, "stop_token_ids", p.stopTokenIds, ReadTokens);
    if (const J* field = Field(value, "context_overflow")) {
        const auto policy = String(*field);
        if (policy == "reject") p.contextOverflow = ContextOverflowPolicy::Reject;
        else if (policy == "truncate") p.contextOverflow = ContextOverflowPolicy::TruncateOldest;
        else throw std::invalid_argument("Invalid context_overflow");
    }
    return p;
}

StopReason Reason(const J& value) {
    const auto s = String(value);
    for (const auto r : {StopReason::EndOfSequence, StopReason::StopToken,
                         StopReason::MaximumLength, StopReason::ContextLimit})
        if (s == ToString(r)) return r;
    throw std::invalid_argument("Invalid stop_reason");
}

J OptionalToken(const std::optional<TokenId>& value) {
    return value ? U(*value) : J::MakeNull();
}

void ReadOptionalToken(const J& value, std::optional<TokenId>& target) {
    if (!value.IsNull()) target = Token(value);
}

J Limits(const RuntimeLimits& l) {
    return Obj({{"maximum_checkpoint_bytes", U(l.maximumCheckpointBytes)},
                {"maximum_memory_bytes", U(l.maximumMemoryBytes)},
                {"maximum_new_tokens", U(l.maximumNewTokens)}});
}

RuntimeLimits ReadLimits(const J& value) {
    RuntimeLimits l;
    Read(value, "maximum_checkpoint_bytes", l.maximumCheckpointBytes, Size);
    Read(value, "maximum_memory_bytes", l.maximumMemoryBytes, Size);
    Read(value, "maximum_new_tokens", l.maximumNewTokens, Size);
    return l;
}

J Plan(const MemoryPlanInfo& p) {
    return Obj({{"parameter_bytes", U(p.parameterBytes)}, {"key_value_cache_bytes", U(p.keyValueCacheBytes)},
        {"workspace_bytes_estimate", U(p.workspaceBytesEstimate)}, {"total_bytes", U(p.totalBytes)}});
}

MemoryPlanInfo ReadPlan(const J& value) {
    MemoryPlanInfo p;
    Read(value, "parameter_bytes", p.parameterBytes, Size);
    Read(value, "key_value_cache_bytes", p.keyValueCacheBytes, Size);
    Read(value, "workspace_bytes_estimate", p.workspaceBytesEstimate, Size);
    Read(value, "total_bytes", p.totalBytes, Size);
    return p;
}

J Strings(const std::vector<std::string>& values) {
    A a;
    for (const auto& value : values) a.push_back(S(value));
    return J::MakeArray(std::move(a));
}

std::vector<std::string> ReadStrings(const J& value) {
    std::vector<std::string> result;
    for (const J& item : Array(value)) result.push_back(String(item));
    return result;
}

// Individual byte-level tokens can split a UTF-8 character. Preserve their
// bytes alongside the human-readable JSON string.
std::string HexBytes(std::string_view bytes) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(bytes.size() * 2U);
    for (const char character : bytes) {
        const auto byte = static_cast<unsigned char>(character);
        result.push_back(digits[byte >> 4U]);
        result.push_back(digits[byte & 15U]);
    }
    return result;
}

std::string ReadHexBytes(const J& value) {
    const auto hex = String(value);
    if (hex.size() % 2U != 0U) throw std::invalid_argument("Invalid byte string");
    auto digit = [](char c) -> unsigned int {
        if (c >= '0' && c <= '9') return static_cast<unsigned int>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<unsigned int>(c - 'a' + 10);
        throw std::invalid_argument("Invalid byte string");
    };
    std::string result;
    for (std::size_t i = 0; i < hex.size(); i += 2U)
        result.push_back(static_cast<char>((digit(hex[i]) << 4U) | digit(hex[i + 1U])));
    return result;
}

}  // namespace

JsonValue Encode(const Error& v) {
    return Obj({{"code", S(std::string(ToString(v.code)))}, {"message", S(v.message)}});
}

JsonValue Encode(const RuntimeStatus& v) {
    return Obj({{"ready", B(v.ready)}, {"api_version", S(v.apiVersion)},
        {"loaded_model_count", U(v.loadedModelCount)}, {"loaded_model_ids", Strings(v.loadedModelIds)},
        {"process_memory_available", B(v.processMemoryAvailable)}, {"resident_bytes", U(v.residentBytes)},
        {"peak_resident_bytes", U(v.peakResidentBytes)}});
}

JsonValue Encode(const ModelInfo& v) {
    return Obj({{"model_id", S(v.modelId)}, {"vocabulary_size", U(v.vocabularySize)},
        {"embedding_dimension", U(v.embeddingDimension)}, {"transformer_layers", U(v.transformerLayers)},
        {"attention_head_count", U(v.attentionHeadCount)}, {"feed_forward_dimension", U(v.feedForwardDimension)},
        {"context_length", U(v.contextLength)}, {"data_type", S(v.dataType)},
        {"positional_encoding", S(v.positionalEncoding)}, {"feed_forward_activation", S(v.feedForwardActivation)},
        {"layer_norm_epsilon", J::MakeNumber(v.layerNormEpsilon)}, {"parameter_count", U(v.parameterCount)},
        {"parameter_bytes", U(v.parameterBytes)}, {"checkpoint_bytes", U(v.checkpointBytes)},
        {"global_step", U(v.globalStep)}, {"limits", Limits(v.limits)}, {"memory_plan", Plan(v.memoryPlan)}});
}

JsonValue Encode(const std::vector<ModelInfo>& v) {
    A a;
    for (const auto& item : v) a.push_back(Encode(item));
    return J::MakeArray(std::move(a));
}

#define CAPABILITY_FIELDS(X) \
    X(nativeCppApi, "native_cpp_api") X(httpApi, "http_api") \
    X(serverSentEvents, "server_sent_events") X(textGeneration, "text_generation") \
    X(streamingGeneration, "streaming_generation") X(conversationalGeneration, "conversational_generation") \
    X(tokenization, "tokenization") X(modelLifecycle, "model_lifecycle") X(runtimeStatus, "runtime_status") \
    X(capabilityDiscovery, "capability_discovery") X(greedyDecoding, "greedy_decoding") \
    X(temperatureSampling, "temperature_sampling") X(topKSampling, "top_k_sampling") \
    X(topPSampling, "top_p_sampling") X(configurableStopTokens, "configurable_stop_tokens") \
    X(contextWindowManagement, "context_window_management") X(memoryPlanning, "memory_planning") \
    X(quantizationInvestigation, "quantization_investigation")

JsonValue Encode(const Capabilities& v) {
    O o{{"features", Strings(v.features)}};
#define WRITE_CAP(member, key) o.emplace(key, B(v.member));
    CAPABILITY_FIELDS(WRITE_CAP)
#undef WRITE_CAP
    return Obj(std::move(o));
}

JsonValue Encode(const TokenizeRequest& v) {
    return Obj({{"model_id", S(v.modelId)}, {"text", S(v.text)},
        {"add_beginning_of_sequence", B(v.addBeginningOfSequence)},
        {"add_end_of_sequence", B(v.addEndOfSequence)}, {"parse_special_tokens", B(v.parseSpecialTokens)}});
}
JsonValue Encode(const TokenizeResponse& v) {
    return Obj({{"model_id", S(v.modelId)}, {"tokens", Tokens(v.tokens)}});
}
JsonValue Encode(const DetokenizeRequest& v) {
    return Obj({{"model_id", S(v.modelId)}, {"tokens", Tokens(v.tokens)},
                {"include_special_tokens", B(v.includeSpecialTokens)}});
}
JsonValue Encode(const DetokenizeResponse& v) {
    return Obj({{"model_id", S(v.modelId)}, {"text", S(v.text)},
                {"text_bytes_hex", S(HexBytes(v.text))}});
}
JsonValue Encode(const GenerationRequest& v) {
    return Obj({{"model_id", S(v.modelId)}, {"prompt", S(v.prompt)}, {"parameters", Parameters(v.parameters)}});
}
JsonValue Encode(const GenerationResponse& v) {
    return Obj({{"model_id", S(v.modelId)}, {"prompt_tokens", Tokens(v.promptTokens)},
        {"generated_tokens", Tokens(v.generatedTokens)}, {"text", S(v.text)},
        {"text_bytes_hex", S(HexBytes(v.text))},
        {"stop_reason", S(std::string(ToString(v.stopReason)))}, {"stop_token", OptionalToken(v.stopToken)},
        {"final_context_tokens", U(v.finalContextTokens)}, {"model_forward_calls", U(v.modelForwardCalls)}});
}
JsonValue Encode(const ChatCompletionRequest& v) {
    A messages;
    for (const auto& message : v.messages)
        messages.push_back(Obj({{"role", S(std::string(ToString(message.role)))}, {"content", S(message.content)}}));
    return Obj({{"model_id", S(v.modelId)}, {"messages", J::MakeArray(std::move(messages))},
                {"parameters", Parameters(v.parameters)}});
}
JsonValue Encode(const ChatCompletionResponse& v) {
    return Obj({{"model_id", S(v.modelId)}, {"content", S(v.content)},
        {"content_bytes_hex", S(HexBytes(v.content))},
        {"stop_reason", S(std::string(ToString(v.stopReason)))}, {"stop_token", OptionalToken(v.stopToken)},
        {"prompt_tokens", U(v.promptTokens)}, {"generated_tokens", U(v.generatedTokens)},
        {"final_context_tokens", U(v.finalContextTokens)}, {"generated_token_ids", Tokens(v.generatedTokenIds)},
        {"model_forward_calls", U(v.modelForwardCalls)}});
}
JsonValue Encode(const GeneratedToken& v) {
    return Obj({{"model_id", S(v.modelId)}, {"index", U(v.index)}, {"token_id", U(v.tokenId)},
        {"text", S(v.text)}, {"text_bytes_hex", S(HexBytes(v.text))}});
}

#define DECODE_BEGIN(Type) \
    template <> Result<Type> Decode(const J& value) { \
        return Parse<Type>(value, [](const J& j) { Type v;
#define READ(key, member, fn) Read(j, key, v.member, fn);
#define DECODE_END return v; }); }
#define COMMON_ID READ("model_id", modelId, String)

DECODE_BEGIN(RuntimeStatus)
    READ("ready", ready, Boolean) READ("api_version", apiVersion, String)
    READ("loaded_model_count", loadedModelCount, Size) READ("loaded_model_ids", loadedModelIds, ReadStrings)
    READ("process_memory_available", processMemoryAvailable, Boolean)
    READ("resident_bytes", residentBytes, Unsigned) READ("peak_resident_bytes", peakResidentBytes, Unsigned)
DECODE_END

DECODE_BEGIN(ModelInfo)
    COMMON_ID READ("vocabulary_size", vocabularySize, Size) READ("embedding_dimension", embeddingDimension, Size)
    READ("transformer_layers", transformerLayers, Size) READ("attention_head_count", attentionHeadCount, Size)
    READ("feed_forward_dimension", feedForwardDimension, Size) READ("context_length", contextLength, Size)
    READ("data_type", dataType, String) READ("positional_encoding", positionalEncoding, String)
    READ("feed_forward_activation", feedForwardActivation, String) READ("layer_norm_epsilon", layerNormEpsilon, Number)
    READ("parameter_count", parameterCount, Size) READ("parameter_bytes", parameterBytes, Size)
    READ("checkpoint_bytes", checkpointBytes, Size) READ("global_step", globalStep, Unsigned)
    READ("limits", limits, ReadLimits) READ("memory_plan", memoryPlan, ReadPlan)
DECODE_END

template <> Result<std::vector<ModelInfo>> Decode(const J& value) {
    return Parse<std::vector<ModelInfo>>(value, [](const J& j) {
        std::vector<ModelInfo> result;
        for (const J& item : Array(j)) {
            auto decoded = Decode<ModelInfo>(item);
            if (!decoded) throw std::invalid_argument(decoded.GetError().message);
            result.push_back(std::move(decoded).Value());
        }
        return result;
    });
}

DECODE_BEGIN(Capabilities)
    READ("features", features, ReadStrings)
#define READ_CAP(member, key) READ(key, member, Boolean)
    CAPABILITY_FIELDS(READ_CAP)
#undef READ_CAP
DECODE_END
DECODE_BEGIN(TokenizeRequest)
    COMMON_ID v.text = String(Required(j, "text"));
    READ("add_beginning_of_sequence", addBeginningOfSequence, Boolean)
    READ("add_end_of_sequence", addEndOfSequence, Boolean) READ("parse_special_tokens", parseSpecialTokens, Boolean)
DECODE_END
DECODE_BEGIN(TokenizeResponse)
    COMMON_ID v.tokens = ReadTokens(Required(j, "tokens"));
DECODE_END
DECODE_BEGIN(DetokenizeRequest)
    COMMON_ID v.tokens = ReadTokens(Required(j, "tokens")); READ("include_special_tokens", includeSpecialTokens, Boolean)
DECODE_END
DECODE_BEGIN(DetokenizeResponse)
    COMMON_ID v.text = String(Required(j, "text"));
    READ("text_bytes_hex", text, ReadHexBytes)
DECODE_END
DECODE_BEGIN(GenerationRequest)
    COMMON_ID v.prompt = String(Required(j, "prompt")); READ("parameters", parameters, ReadParameters)
DECODE_END
DECODE_BEGIN(GenerationResponse)
    COMMON_ID READ("prompt_tokens", promptTokens, ReadTokens) READ("generated_tokens", generatedTokens, ReadTokens)
    READ("text", text, String) READ("stop_reason", stopReason, Reason)
    READ("text_bytes_hex", text, ReadHexBytes)
    if (const J* f = Field(j, "stop_token")) ReadOptionalToken(*f, v.stopToken);
    READ("final_context_tokens", finalContextTokens, Size) READ("model_forward_calls", modelForwardCalls, Size)
DECODE_END
DECODE_BEGIN(ChatCompletionRequest)
    COMMON_ID READ("parameters", parameters, ReadParameters)
    for (const J& item : Array(Required(j, "messages"))) {
        const auto role = String(Required(item, "role"));
        ChatRole r;
        if (role == "system") r = ChatRole::System;
        else if (role == "user") r = ChatRole::User;
        else if (role == "assistant") r = ChatRole::Assistant;
        else throw std::invalid_argument("Invalid chat role");
        v.messages.push_back({r, String(Required(item, "content"))});
    }
DECODE_END
DECODE_BEGIN(ChatCompletionResponse)
    COMMON_ID READ("content", content, String) READ("stop_reason", stopReason, Reason)
    READ("content_bytes_hex", content, ReadHexBytes)
    if (const J* f = Field(j, "stop_token")) ReadOptionalToken(*f, v.stopToken);
    READ("prompt_tokens", promptTokens, Size) READ("generated_tokens", generatedTokens, Size)
    READ("final_context_tokens", finalContextTokens, Size) READ("generated_token_ids", generatedTokenIds, ReadTokens)
    READ("model_forward_calls", modelForwardCalls, Size)
DECODE_END
DECODE_BEGIN(GeneratedToken)
    COMMON_ID READ("index", index, Size) READ("token_id", tokenId, Token) READ("text", text, String)
    READ("text_bytes_hex", text, ReadHexBytes)
DECODE_END
DECODE_BEGIN(Error)
    v.message = String(Required(j, "message"));
    const auto code = String(Required(j, "code"));
    for (const auto c : {ErrorCode::Ok, ErrorCode::InvalidArgument, ErrorCode::OutOfRange,
        ErrorCode::NotFound, ErrorCode::Conflict, ErrorCode::IoFailure, ErrorCode::OutOfMemory,
        ErrorCode::NotSupported, ErrorCode::Cancelled, ErrorCode::InternalError})
        if (code == ToString(c)) { v.code = c; return v; }
    throw std::invalid_argument("Unknown error code");
DECODE_END

#undef COMMON_ID
#undef READ
#undef DECODE_END
#undef DECODE_BEGIN
#undef CAPABILITY_FIELDS

}  // namespace alaitake::api::serialization
