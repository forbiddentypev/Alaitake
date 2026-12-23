#include "Alaitake/SDK/Alaitake.h"
#include "Alaitake/SDK/Client.h"
#include "Alaitake/SDK/RemoteClient.h"
#include "API/Serialization/Contract.h"
#include "Model/ModelFactory.h"
#include "Model/Tokenization/Tokenizer.h"
#include "Training/Checkpoints/Checkpoint.h"
#include "Tests/TestHarness.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

namespace api = alaitake::api;
namespace sdk = alaitake::sdk;

template <typename T>
T Require(api::Result<T> result) {
    if (!result) throw std::runtime_error(result.GetError().ToString());
    return std::move(result).Value();
}

template <typename T>
T RequireCore(alaitake::Result<T> result) {
    if (!result) throw std::runtime_error(result.Error().ToString());
    return std::move(result).Value();
}

class Fixture {
public:
    Fixture() {
        static std::atomic<unsigned int> counter{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        directory = std::filesystem::temp_directory_path() /
            ("alaitake-api-" + std::to_string(stamp) + "-" + std::to_string(counter++));
        if (!std::filesystem::create_directory(directory))
            throw std::runtime_error("Cannot create fixture directory");
        try {
            alaitake::TokenizerTrainingOptions options;
            options.vocabularySize = 260;
            auto tokenizer = RequireCore(alaitake::Tokenizer::TrainByteLevelBpe("fixture", options));
            tokenizerPath = (directory / "tokenizer.ala").string();
            auto saved = tokenizer.Save(tokenizerPath);
            if (!saved) throw std::runtime_error(saved.ToString());

            alaitake::ModelConfig config;
            config.vocabularySize = tokenizer.GetVocabulary().Size();
            config.embeddingDimension = 8;
            config.transformerLayers = 1;
            config.attentionHeadCount = 2;
            config.feedForwardDimension = 16;
            config.contextLength = 64;
            auto model = RequireCore(alaitake::ModelFactory::Create(config, 42));
            const auto encoded = RequireCore(tokenizer.Encode("A"));
            model.MutableParameterTensors().back()->Data<float>()[encoded.at(0)] = 1000.0F;
            alaitake::Checkpoint checkpoint;
            checkpoint.modelConfig = config;
            for (const auto* parameter : model.ParameterTensors()) {
                checkpoint.parameters.push_back(*parameter);
                auto zero = RequireCore(alaitake::Tensor::Zeros(parameter->Type(), parameter->Shape()));
                checkpoint.optimizerState.firstMoments.push_back(zero);
                checkpoint.optimizerState.secondMoments.push_back(std::move(zero));
                checkpoint.optimizerState.parameterStepCounts.push_back(0);
            }
            checkpointPath = (directory / "model.ckpt").string();
            saved = checkpoint.Save(checkpointPath);
            if (!saved) throw std::runtime_error(saved.ToString());
        } catch (...) {
            std::error_code error;
            std::filesystem::remove_all(directory, error);
            throw;
        }
    }
    ~Fixture() {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
    api::ModelLoadRequest Request(std::string id = "test") const {
        api::ModelLoadRequest request;
        request.modelId = std::move(id);
        request.checkpointPath = checkpointPath;
        request.tokenizerPath = tokenizerPath;
        return request;
    }
private:
    std::filesystem::path directory;
    std::string checkpointPath;
    std::string tokenizerPath;
};

}  // namespace

ALAITAKE_TEST_CASE(NativeLifecycleAndGeneration) {
    Fixture fixture;
    auto client = Require(sdk::Client::Create());
    ALAITAKE_EXPECT_TRUE(client.GetStatus().ready);
    ALAITAKE_EXPECT_FALSE(client.GetModelInfo());
    ALAITAKE_EXPECT_TRUE(client.LoadModel(fixture.Request()));
    ALAITAKE_EXPECT_EQ(Require(client.GetModelInfo()).modelId, "test");
    ALAITAKE_EXPECT_EQ(client.LoadModel(fixture.Request()).code, api::ErrorCode::Conflict);
    const auto encoded = Require(client.Tokenize("Hello, world!", "test", true, true));
    ALAITAKE_EXPECT_EQ(Require(client.Detokenize(encoded.tokens)).text, "Hello, world!");

    api::GenerationRequest request;
    request.prompt = "Hello";
    request.parameters.maxNewTokens = 3;
    std::string streamed;
    std::size_t count = 0;
    api::StreamCallbacks callbacks;
    callbacks.onToken = [&](const api::GeneratedToken& token) {
        ALAITAKE_EXPECT_EQ(token.index, count++);
        streamed += token.text;
        return api::Error::Ok();
    };
    const auto response = Require(client.Generate(request, callbacks));
    ALAITAKE_EXPECT_EQ(response.text, "AAA");
    ALAITAKE_EXPECT_EQ(streamed, response.text);
    ALAITAKE_EXPECT_EQ(count, std::size_t{3});
    callbacks.cancellation.Cancel();
    auto cancelled = client.Generate(request, callbacks);
    ALAITAKE_EXPECT_FALSE(cancelled);
    if (!cancelled) ALAITAKE_EXPECT_EQ(cancelled.GetError().code, api::ErrorCode::Cancelled);
    api::StreamCallbacks failed;
    failed.onToken = [](const auto&) { return api::Error::Make(api::ErrorCode::Conflict, "stop"); };
    auto failure = client.Generate(request, failed);
    ALAITAKE_EXPECT_FALSE(failure);
    if (!failure) ALAITAKE_EXPECT_EQ(failure.GetError().code, api::ErrorCode::Conflict);

    ALAITAKE_EXPECT_TRUE(client.LoadModel(fixture.Request("other")));
    ALAITAKE_EXPECT_FALSE(client.GetModelInfo());
    ALAITAKE_EXPECT_EQ(Require(client.ListModels()).size(), std::size_t{2});
    ALAITAKE_EXPECT_TRUE(client.UnloadModel("other"));
    ALAITAKE_EXPECT_TRUE(client.UnloadAll());
    ALAITAKE_EXPECT_FALSE(client.Generate(request));
}

ALAITAKE_TEST_CASE(HttpAndSdkRoundTrip) {
    Fixture fixture;
    auto client = Require(sdk::Client::Create());
    ALAITAKE_EXPECT_TRUE(client.LoadModel(fixture.Request()));
    api::HttpServerOptions options;
    options.port = 0;
    api::HttpServer server(client.NativeRuntime(), options);
    const auto started = server.Start();
    if (!started) throw std::runtime_error(started.ToString());
    if (!server.IsRunning()) return;
    sdk::RemoteConfiguration config;
    config.baseUrl = server.BaseUrl();
    auto remote = Require(sdk::RemoteClient::Create(config));
    ALAITAKE_EXPECT_TRUE(Require(remote.GetStatus()).ready);
    ALAITAKE_EXPECT_TRUE(Require(remote.GetCapabilities()).serverSentEvents);
    ALAITAKE_EXPECT_EQ(Require(remote.ListModels()).size(), std::size_t{1});
    ALAITAKE_EXPECT_EQ(Require(remote.GetModelInfo("test")).embeddingDimension, std::size_t{8});
    auto missing = remote.GetModelInfo("missing");
    ALAITAKE_EXPECT_FALSE(missing);
    if (!missing) ALAITAKE_EXPECT_EQ(missing.GetError().code, api::ErrorCode::NotFound);
    api::TokenizeRequest tokenize;
    tokenize.text = "Hello";
    auto tokens = Require(remote.Tokenize(tokenize));
    ALAITAKE_EXPECT_EQ(Require(remote.Detokenize({{}, tokens.tokens, false})).text, "Hello");

    api::GenerationRequest request;
    request.prompt = "Hello";
    request.parameters.maxNewTokens = 3;
    const auto normal = Require(remote.Generate(request));
    std::string streamed;
    api::StreamCallbacks callbacks;
    callbacks.onToken = [&](const auto& token) {
        streamed += token.text;
        return api::Error::Ok();
    };
    const auto result = Require(remote.StreamGenerate(request, callbacks));
    ALAITAKE_EXPECT_EQ(normal.text, result.text);
    ALAITAKE_EXPECT_EQ(streamed, result.text);
    api::ChatCompletionRequest chat;
    chat.messages = {{api::ChatRole::User, "Hello"}};
    chat.parameters.maxNewTokens = 2;
    const auto chatResult = Require(remote.StreamChatCompletions(chat));
    ALAITAKE_EXPECT_EQ(chatResult.content, "AA");
    chat.messages.clear();
    auto invalid = remote.ChatCompletions(chat);
    ALAITAKE_EXPECT_FALSE(invalid);
    if (!invalid) ALAITAKE_EXPECT_EQ(invalid.GetError().code, api::ErrorCode::InvalidArgument);
    server.Stop();
    ALAITAKE_EXPECT_FALSE(server.IsRunning());
    ALAITAKE_EXPECT_TRUE(server.Start());
}

ALAITAKE_TEST_CASE(JsonContractPreservesByteTokensAndSeeds) {
    using namespace api::serialization;
    api::GeneratedToken token;
    token.text = std::string("\xc3", 1);
    auto json = ParseJson(SerializeJson(Encode(token)));
    if (!json) throw std::runtime_error(json.GetError().ToString());
    ALAITAKE_EXPECT_EQ(Require(Decode<api::GeneratedToken>(json.Value())).text, token.text);
    api::GenerationRequest request;
    request.prompt = "test";
    request.parameters.seed = UINT64_MAX;
    json = ParseJson(SerializeJson(Encode(request)));
    if (!json) throw std::runtime_error(json.GetError().ToString());
    ALAITAKE_EXPECT_EQ(Require(Decode<api::GenerationRequest>(json.Value())).parameters.seed, UINT64_MAX);
    ALAITAKE_EXPECT_FALSE(ParseJson("{\"x\":1,\"x\":2}"));
    auto wrong = ParseJson("{\"prompt\":42}");
    ALAITAKE_EXPECT_TRUE(wrong);
    if (wrong) ALAITAKE_EXPECT_FALSE(Decode<api::GenerationRequest>(wrong.Value()));
}
