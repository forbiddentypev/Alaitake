#include "Alaitake/API/Runtime.h"

#include "API/Native/ChatPrompt.h"
#include "Core/Numerical/DataType.h"
#include "Core/Status.h"
#include "Runtime/Core/RuntimeTypes.h"
#include "Runtime/Inference/InferenceEngine.h"
#include "Runtime/Memory/ProcessMemory.h"

#include <cctype>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace alaitake::api {
namespace {

Error FromStatus(const Status& status) {
    if (status.IsOk()) {
        return Error::Ok();
    }
    ErrorCode code = ErrorCode::InternalError;
    switch (status.Code()) {
        case ::alaitake::ErrorCode::Ok:
            return Error::Ok();
        case ::alaitake::ErrorCode::InvalidArgument:
            code = ErrorCode::InvalidArgument;
            break;
        case ::alaitake::ErrorCode::OutOfRange:
            code = ErrorCode::OutOfRange;
            break;
        case ::alaitake::ErrorCode::NotFound:
            code = ErrorCode::NotFound;
            break;
        case ::alaitake::ErrorCode::IoFailure:
            code = ErrorCode::IoFailure;
            break;
        case ::alaitake::ErrorCode::OutOfMemory:
            code = ErrorCode::OutOfMemory;
            break;
        case ::alaitake::ErrorCode::NotSupported:
            code = ErrorCode::NotSupported;
            break;
        case ::alaitake::ErrorCode::Cancelled:
            code = ErrorCode::Cancelled;
            break;
        case ::alaitake::ErrorCode::InternalError:
            code = ErrorCode::InternalError;
            break;
    }
    return Error::Make(code, status.Message());
}

Status ToStatus(const Error& error) {
    if (error.IsOk()) {
        return Status::Ok();
    }
    ::alaitake::ErrorCode code = ::alaitake::ErrorCode::InternalError;
    switch (error.code) {
        case ErrorCode::Ok:
            return Status::Ok();
        case ErrorCode::InvalidArgument:
            code = ::alaitake::ErrorCode::InvalidArgument;
            break;
        case ErrorCode::OutOfRange:
            code = ::alaitake::ErrorCode::OutOfRange;
            break;
        case ErrorCode::NotFound:
            code = ::alaitake::ErrorCode::NotFound;
            break;
        case ErrorCode::Conflict:
            code = ::alaitake::ErrorCode::InvalidArgument;
            break;
        case ErrorCode::IoFailure:
            code = ::alaitake::ErrorCode::IoFailure;
            break;
        case ErrorCode::OutOfMemory:
            code = ::alaitake::ErrorCode::OutOfMemory;
            break;
        case ErrorCode::NotSupported:
            code = ::alaitake::ErrorCode::NotSupported;
            break;
        case ErrorCode::Cancelled:
            code = ::alaitake::ErrorCode::Cancelled;
            break;
        case ErrorCode::InternalError:
            code = ::alaitake::ErrorCode::InternalError;
            break;
    }
    return Status::Failure(code, error.message);
}

template <typename Function>
auto GuardResult(const char* operation, Function&& function)
    -> decltype(function()) {
    using ReturnType = decltype(function());
    try {
        return function();
    } catch (const std::bad_alloc&) {
        return ReturnType::Failure(Error::Make(
            ErrorCode::OutOfMemory,
            std::string(operation) + " failed: out of memory"));
    } catch (const std::exception& exception) {
        return ReturnType::Failure(Error::Make(
            ErrorCode::InternalError,
            std::string(operation) + " failed: " + exception.what()));
    } catch (...) {
        return ReturnType::Failure(Error::Make(
            ErrorCode::InternalError,
            std::string(operation) + " failed: unknown exception"));
    }
}

template <typename Function>
Error GuardError(const char* operation, Function&& function) {
    try {
        return function();
    } catch (const std::bad_alloc&) {
        return Error::Make(
            ErrorCode::OutOfMemory,
            std::string(operation) + " failed: out of memory");
    } catch (const std::exception& exception) {
        return Error::Make(
            ErrorCode::InternalError,
            std::string(operation) + " failed: " + exception.what());
    } catch (...) {
        return Error::Make(
            ErrorCode::InternalError,
            std::string(operation) + " failed: unknown exception");
    }
}

bool IsAllowedModelIdCharacter(char character) noexcept {
    if (character == '-' || character == '_' || character == '.') {
        return true;
    }
    const unsigned char byte = static_cast<unsigned char>(character);
    return std::isalnum(byte) != 0;
}

bool ValidateModelId(std::string_view modelId) {
    if (modelId.empty() || modelId.size() > 128U || modelId == "." ||
        modelId == "..") {
        return false;
    }
    for (const char character : modelId) {
        if (!IsAllowedModelIdCharacter(character)) {
            return false;
        }
    }
    return true;
}

::alaitake::RuntimeLimits ToInternalLimits(const RuntimeLimits& limits) {
    return {limits.maximumCheckpointBytes, limits.maximumMemoryBytes,
            limits.maximumNewTokens};
}

std::string DeriveModelId(const std::string& checkpointPath) {
    std::string stem = std::filesystem::path(checkpointPath).stem().string();
    std::string identifier;
    identifier.reserve(stem.size());
    for (const char character : stem) {
        identifier.push_back(IsAllowedModelIdCharacter(character)
                                 ? character
                                 : '-');
    }
    while (!identifier.empty() && identifier.front() == '-') {
        identifier.erase(identifier.begin());
    }
    while (!identifier.empty() && identifier.back() == '-') {
        identifier.pop_back();
    }
    if (identifier.empty() || identifier == "." || identifier == "..") {
        identifier = "model";
    }
    if (identifier.size() > 128U) {
        identifier.resize(128U);
    }
    return identifier;
}

std::string DataTypeLabel(DataType type) {
    switch (type) {
        case DataType::Float32:
            return "float32";
        case DataType::Float64:
            return "float64";
        case DataType::Int32:
            return "int32";
        case DataType::Int64:
            return "int64";
        case DataType::UInt8:
            return "uint8";
    }
    return "unknown";
}

std::string ActivationLabel(ActivationType activation) {
    switch (activation) {
        case ActivationType::Relu:
            return "relu";
        case ActivationType::Gelu:
            return "gelu";
    }
    return "gelu";
}

ModelInfo BuildModelInfo(const std::string& modelId,
                         const InferenceEngine& engine,
                         const RuntimeLimits& limits) {
    const LoadedModelInfo& loaded = engine.ModelInfo();
    const ModelConfig& config = loaded.configuration;
    const RuntimeMemoryPlan& plan = engine.MemoryPlan();

    ModelInfo info;
    info.modelId = modelId;
    info.vocabularySize = config.vocabularySize;
    info.embeddingDimension = config.embeddingDimension;
    info.transformerLayers = config.transformerLayers;
    info.attentionHeadCount = config.attentionHeadCount;
    info.feedForwardDimension = config.feedForwardDimension;
    info.contextLength = config.contextLength;
    info.dataType = DataTypeLabel(config.dataType);
    info.positionalEncoding = "learned-absolute";
    info.feedForwardActivation = ActivationLabel(config.feedForwardActivation);
    info.layerNormEpsilon = config.layerNormEpsilon;
    info.parameterCount = loaded.parameterCount;
    info.parameterBytes = loaded.parameterBytes;
    info.checkpointBytes = loaded.checkpointBytes;
    info.globalStep = loaded.globalStep;
    info.limits = limits;
    info.memoryPlan.parameterBytes = plan.parameterBytes;
    info.memoryPlan.keyValueCacheBytes = plan.keyValueCacheBytes;
    info.memoryPlan.workspaceBytesEstimate = plan.workspaceBytesEstimate;
    info.memoryPlan.totalBytes = plan.TotalBytes();
    return info;
}

GenerationOptions ToInternalOptions(const GenerationParameters& parameters) {
    GenerationOptions options;
    options.maxNewTokens = parameters.maxNewTokens;
    options.temperature = parameters.temperature;
    options.topK = parameters.topK;
    options.topP = parameters.topP;
    options.seed = parameters.seed;
    options.stopOnEndOfSequence = parameters.stopOnEndOfSequence;
    options.allowSpecialTokens = parameters.allowSpecialTokens;
    options.stopTokenIds = parameters.stopTokenIds;
    options.contextOverflow =
        parameters.contextOverflow == ContextOverflowPolicy::Reject
            ? ::alaitake::ContextOverflowPolicy::Reject
            : ::alaitake::ContextOverflowPolicy::TruncateOldest;
    return options;
}

StopReason FromInternalStopReason(::alaitake::StopReason reason) {
    switch (reason) {
        case ::alaitake::StopReason::EndOfSequence:
            return StopReason::EndOfSequence;
        case ::alaitake::StopReason::StopToken:
            return StopReason::StopToken;
        case ::alaitake::StopReason::MaximumLength:
            return StopReason::MaximumLength;
        case ::alaitake::StopReason::ContextLimit:
            return StopReason::ContextLimit;
    }
    return StopReason::MaximumLength;
}

}  // namespace

struct Runtime::Impl {
    struct Session {
        std::shared_ptr<InferenceEngine> engine;
        ModelInfo info;
    };

    struct Resolved {
        std::string modelId;
        std::shared_ptr<const Session> session;
    };

    Result<Resolved> Resolve(std::string_view requestedModelId) const {
        std::lock_guard<std::mutex> lock(mutex);
        if (requestedModelId.empty()) {
            if (sessions.empty()) {
                return Result<Resolved>::Failure(Error::Make(
                    ErrorCode::NotFound, "No model is loaded"));
            }
            if (sessions.size() > 1U) {
                return Result<Resolved>::Failure(Error::Make(
                    ErrorCode::InvalidArgument,
                    "model_id is required when multiple models are loaded"));
            }
            const auto only = sessions.begin();
            return Result<Resolved>::Success(
                Resolved{only->first, only->second});
        }
        const auto found = sessions.find(requestedModelId);
        if (found == sessions.end()) {
            return Result<Resolved>::Failure(Error::Make(
                ErrorCode::NotFound,
                "Model not found: " + std::string(requestedModelId)));
        }
        return Result<Resolved>::Success(
            Resolved{found->first, found->second});
    }

    RuntimeConfiguration configuration;
    mutable std::mutex mutex;
    std::map<std::string, std::shared_ptr<Session>, std::less<>> sessions;
};

Runtime::Runtime(std::unique_ptr<Impl> impl)
    : mImpl(std::move(impl)) {}

Runtime::Runtime(Runtime&&) noexcept = default;
Runtime& Runtime::operator=(Runtime&&) noexcept = default;
Runtime::~Runtime() = default;

Result<Runtime> Runtime::Create(RuntimeConfiguration configuration) {
    return GuardResult(
        "Runtime::Create", [configuration = std::move(configuration)]() mutable {
            const Status limitsStatus =
                ValidateRuntimeLimits(ToInternalLimits(configuration.defaultLimits));
            if (!limitsStatus) {
                return Result<Runtime>::Failure(FromStatus(limitsStatus));
            }
            if (configuration.maximumLoadedModels == 0U) {
                return Result<Runtime>::Failure(Error::Make(
                    ErrorCode::InvalidArgument,
                    "Maximum loaded model count must be greater than zero"));
            }
            auto impl = std::make_unique<Impl>();
            impl->configuration = std::move(configuration);
            return Result<Runtime>::Success(
                Runtime(std::move(impl)));
        });
}

Error Runtime::LoadModel(const ModelLoadRequest& request) {
    return GuardError("Runtime::LoadModel", [this, &request]() -> Error {
        if (mImpl == nullptr) {
            return Error::Make(ErrorCode::InvalidArgument,
                               "Runtime is not initialized");
        }
        if (request.checkpointPath.empty()) {
            return Error::Make(ErrorCode::InvalidArgument,
                               "checkpoint_path must not be empty");
        }
        if (request.tokenizerPath.empty()) {
            return Error::Make(ErrorCode::InvalidArgument,
                               "tokenizer_path must not be empty");
        }

        std::string modelId;
        if (!request.modelId.empty()) {
            if (!ValidateModelId(request.modelId)) {
                return Error::Make(
                    ErrorCode::InvalidArgument,
                    "model_id must be 1-128 characters using [A-Za-z0-9._-]");
            }
            modelId = request.modelId;
        } else {
            modelId = DeriveModelId(request.checkpointPath);
        }

        const RuntimeLimits limits =
            request.limits.has_value()
                ? *request.limits
                : mImpl->configuration.defaultLimits;
        const Status limitsStatus = ValidateRuntimeLimits(ToInternalLimits(limits));
        if (!limitsStatus) {
            return FromStatus(limitsStatus);
        }

        ::alaitake::Result<InferenceEngine> loaded = InferenceEngine::Load(
            request.checkpointPath, request.tokenizerPath, ToInternalLimits(limits));
        if (!loaded) {
            return FromStatus(loaded.Error());
        }
        auto engine = std::make_shared<InferenceEngine>(
            std::move(loaded).Value());
        auto session = std::make_shared<Impl::Session>();
        session->info = BuildModelInfo(modelId, *engine, limits);
        session->engine = std::move(engine);

        std::lock_guard<std::mutex> lock(mImpl->mutex);
        const auto existing = mImpl->sessions.find(modelId);
        if (existing != mImpl->sessions.end() && !request.replaceExisting) {
            return Error::Make(
                ErrorCode::Conflict,
                "A model with this model_id is already loaded: " + modelId);
        }
        if (existing == mImpl->sessions.end() &&
            mImpl->sessions.size() >=
                mImpl->configuration.maximumLoadedModels) {
            return Error::Make(
                ErrorCode::OutOfMemory,
                "Maximum number of loaded models reached");
        }
        mImpl->sessions[modelId] = std::move(session);
        return Error::Ok();
    });
}

Error Runtime::UnloadModel(std::string_view modelId) {
    return GuardError("Runtime::UnloadModel", [this, modelId]() -> Error {
        if (mImpl == nullptr) {
            return Error::Make(ErrorCode::InvalidArgument,
                               "Runtime is not initialized");
        }
        if (modelId.empty()) {
            return Error::Make(ErrorCode::InvalidArgument,
                               "model_id must not be empty");
        }
        std::lock_guard<std::mutex> lock(mImpl->mutex);
        const auto found = mImpl->sessions.find(modelId);
        if (found == mImpl->sessions.end()) {
            return Error::Make(
                ErrorCode::NotFound,
                "Model not found: " + std::string(modelId));
        }
        mImpl->sessions.erase(found);
        return Error::Ok();
    });
}

Error Runtime::UnloadAll() {
    return GuardError("Runtime::UnloadAll", [this]() -> Error {
        if (mImpl == nullptr) {
            return Error::Make(ErrorCode::InvalidArgument,
                               "Runtime is not initialized");
        }
        std::lock_guard<std::mutex> lock(mImpl->mutex);
        mImpl->sessions.clear();
        return Error::Ok();
    });
}

Result<ModelInfo> Runtime::GetModelInfo(
    std::string_view modelId) const {
    return GuardResult(
        "Runtime::GetModelInfo", [this, modelId]() -> Result<ModelInfo> {
            if (mImpl == nullptr) {
                return Result<ModelInfo>::Failure(Error::Make(
                    ErrorCode::InvalidArgument, "Runtime is not initialized"));
            }
            Result<Impl::Resolved> resolved = mImpl->Resolve(modelId);
            if (!resolved) {
                return Result<ModelInfo>::Failure(resolved.GetError());
            }
            return Result<ModelInfo>::Success(
                resolved.Value().session->info);
        });
}

Result<std::vector<ModelInfo>> Runtime::ListModels() const {
    return GuardResult(
        "Runtime::ListModels", [this]() -> Result<std::vector<ModelInfo>> {
            if (mImpl == nullptr) {
                return Result<std::vector<ModelInfo>>::Failure(Error::Make(
                    ErrorCode::InvalidArgument, "Runtime is not initialized"));
            }
            std::vector<ModelInfo> models;
            {
                std::lock_guard<std::mutex> lock(mImpl->mutex);
                models.reserve(mImpl->sessions.size());
                for (const auto& entry : mImpl->sessions) {
                    models.push_back(entry.second->info);
                }
            }
            return Result<std::vector<ModelInfo>>::Success(
                std::move(models));
        });
}

Capabilities Runtime::GetCapabilities() const {
    Capabilities capabilities;
    try {
        capabilities.features = {
            "native-cpp-api",
            "http-api",
            "sse-streaming",
            "text-generation",
            "streaming-generation",
            "conversational-generation",
            "tokenization",
            "detokenization",
            "model-lifecycle",
            "model-inspection",
            "capability-discovery",
            "runtime-status",
            "sampling.greedy",
            "sampling.temperature",
            "sampling.top-k",
            "sampling.top-p",
            "stop-on-eos",
            "custom-stop-tokens",
            "context-window-management",
            "memory-planning",
            "quantization-investigation",
        };
    } catch (...) {
        capabilities.features.clear();
    }
    return capabilities;
}

RuntimeStatus Runtime::GetStatus() const {
    RuntimeStatus status;
    status.apiVersion = std::string(VersionString);
    status.ready = mImpl != nullptr;
    if (mImpl != nullptr) {
        try {
            std::lock_guard<std::mutex> lock(mImpl->mutex);
            status.loadedModelCount = mImpl->sessions.size();
            status.loadedModelIds.reserve(mImpl->sessions.size());
            for (const auto& entry : mImpl->sessions) {
                status.loadedModelIds.push_back(entry.first);
            }
        } catch (...) {
            status.ready = false;
        }
    }
    const ::alaitake::ProcessMemoryUsage memory =
        ::alaitake::QueryProcessMemoryUsage();
    status.processMemoryAvailable = memory.available;
    status.residentBytes = memory.residentBytes;
    status.peakResidentBytes = memory.peakResidentBytes;
    return status;
}

Result<TokenizeResponse> Runtime::Tokenize(
    const TokenizeRequest& request) const {
    return GuardResult(
        "Runtime::Tokenize", [this, &request]() -> Result<TokenizeResponse> {
            if (mImpl == nullptr) {
                return Result<TokenizeResponse>::Failure(Error::Make(
                    ErrorCode::InvalidArgument, "Runtime is not initialized"));
            }
            Result<Impl::Resolved> resolved = mImpl->Resolve(request.modelId);
            if (!resolved) {
                return Result<TokenizeResponse>::Failure(
                    resolved.GetError());
            }
            EncodeOptions options;
            options.addBeginningOfSequence =
                request.addBeginningOfSequence;
            options.addEndOfSequence = request.addEndOfSequence;
            options.parseSpecialTokens = request.parseSpecialTokens;
            ::alaitake::Result<std::vector<TokenId>> encoded =
                resolved.Value().session->engine->Encode(request.text,
                                                          options);
            if (!encoded) {
                return Result<TokenizeResponse>::Failure(
                    FromStatus(encoded.Error()));
            }
            TokenizeResponse response;
            response.modelId = resolved.Value().modelId;
            response.tokens = std::move(encoded).Value();
            return Result<TokenizeResponse>::Success(std::move(response));
        });
}

Result<DetokenizeResponse> Runtime::Detokenize(
    const DetokenizeRequest& request) const {
    return GuardResult(
        "Runtime::Detokenize",
        [this, &request]() -> Result<DetokenizeResponse> {
            if (mImpl == nullptr) {
                return Result<DetokenizeResponse>::Failure(Error::Make(
                    ErrorCode::InvalidArgument, "Runtime is not initialized"));
            }
            Result<Impl::Resolved> resolved = mImpl->Resolve(request.modelId);
            if (!resolved) {
                return Result<DetokenizeResponse>::Failure(
                    resolved.GetError());
            }
            DecodeOptions options;
            options.includeSpecialTokens = request.includeSpecialTokens;
            ::alaitake::Result<std::string> decoded =
                resolved.Value().session->engine->Decode(request.tokens,
                                                          options);
            if (!decoded) {
                return Result<DetokenizeResponse>::Failure(
                    FromStatus(decoded.Error()));
            }
            DetokenizeResponse response;
            response.modelId = resolved.Value().modelId;
            response.text = std::move(decoded).Value();
            return Result<DetokenizeResponse>::Success(std::move(response));
        });
}

Result<GenerationResponse> Runtime::Generate(
    const GenerationRequest& request,
    const StreamCallbacks& callbacks) const {
    return GuardResult(
        "Runtime::Generate",
        [this, &request, &callbacks]() -> Result<GenerationResponse> {
            if (mImpl == nullptr) {
                return Result<GenerationResponse>::Failure(Error::Make(
                    ErrorCode::InvalidArgument, "Runtime is not initialized"));
            }
            if (callbacks.cancellation.IsCancelled()) {
                return Result<GenerationResponse>::Failure(Error::Make(
                    ErrorCode::Cancelled, "Generation was cancelled"));
            }
            Result<Impl::Resolved> resolved = mImpl->Resolve(request.modelId);
            if (!resolved) {
                return Result<GenerationResponse>::Failure(
                    resolved.GetError());
            }
            const std::string modelId = resolved.Value().modelId;
            const GenerationOptions options =
                ToInternalOptions(request.parameters);
            std::size_t tokenIndex = 0U;
            std::optional<Error> callbackFailure;
            TokenCallback tokenCallback =
                [&callbacks, &modelId, &tokenIndex, &callbackFailure](
                    TokenId tokenId,
                    std::string_view text) -> Status {
                if (callbacks.cancellation.IsCancelled()) {
                    return Status::Failure(::alaitake::ErrorCode::Cancelled,
                                           "Generation was cancelled");
                }
                if (callbacks.onToken) {
                    GeneratedToken generated;
                    generated.modelId = modelId;
                    generated.index = tokenIndex;
                    generated.tokenId = tokenId;
                    generated.text.assign(text.data(), text.size());
                    const Error callbackError = callbacks.onToken(generated);
                    if (!callbackError.IsOk()) {
                        callbackFailure = callbackError;
                        return ToStatus(callbackError);
                    }
                }
                ++tokenIndex;
                return Status::Ok();
            };
            ::alaitake::Result<::alaitake::GenerationResult> result =
                resolved.Value().session->engine->Generate(
                    request.prompt, options, tokenCallback);
            if (!result) {
                if (callbackFailure) {
                    return Result<GenerationResponse>::Failure(*callbackFailure);
                }
                return Result<GenerationResponse>::Failure(
                    FromStatus(result.Error()));
            }
            const ::alaitake::GenerationResult& generated = result.Value();
            GenerationResponse response;
            response.modelId = modelId;
            response.promptTokens = generated.promptTokenIds;
            response.generatedTokens = generated.generatedTokenIds;
            response.text = generated.generatedText;
            response.stopReason =
                FromInternalStopReason(generated.stopReason);
            response.stopToken = generated.stopToken;
            response.finalContextTokens = generated.finalContextTokens;
            response.modelForwardCalls = generated.modelForwardCalls;
            return Result<GenerationResponse>::Success(std::move(response));
        });
}

Result<ChatCompletionResponse> Runtime::ChatCompletions(
    const ChatCompletionRequest& request,
    const StreamCallbacks& callbacks) const {
    return GuardResult(
        "Runtime::ChatCompletions",
        [this, &request, &callbacks]() -> Result<ChatCompletionResponse> {
            if (mImpl == nullptr) {
                return Result<ChatCompletionResponse>::Failure(Error::Make(
                    ErrorCode::InvalidArgument, "Runtime is not initialized"));
            }
            ::alaitake::Result<std::string> prompt =
                FormatConversationPrompt(request.messages);
            if (!prompt) {
                return Result<ChatCompletionResponse>::Failure(
                    FromStatus(prompt.Error()));
            }
            GenerationRequest generationRequest;
            generationRequest.modelId = request.modelId;
            generationRequest.prompt = std::move(prompt).Value();
            generationRequest.parameters = request.parameters;
            Result<GenerationResponse> generated =
                Runtime::Generate(generationRequest, callbacks);
            if (!generated) {
                return Result<ChatCompletionResponse>::Failure(
                    generated.GetError());
            }
            const GenerationResponse& value = generated.Value();
            ChatCompletionResponse response;
            response.modelId = value.modelId;
            response.content = value.text;
            response.stopReason = value.stopReason;
            response.stopToken = value.stopToken;
            response.promptTokens = value.promptTokens.size();
            response.generatedTokens = value.generatedTokens.size();
            response.finalContextTokens = value.finalContextTokens;
            response.generatedTokenIds = value.generatedTokens;
            response.modelForwardCalls = value.modelForwardCalls;
            return Result<ChatCompletionResponse>::Success(
                std::move(response));
        });
}

}  // namespace alaitake::api
