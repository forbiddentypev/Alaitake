#include "Alaitake/SDK/Alaitake.h"
#include "Alaitake/SDK/Client.h"
#include "Alaitake/SDK/RemoteClient.h"

#include <iostream>
#include <string>

namespace {

int Report(const alaitake::api::Error& error) {
    std::cerr << error.ToString() << '\n';
    return 1;
}

int Local(const std::string& checkpoint, const std::string& tokenizer,
          const std::string& prompt, bool serve) {
    auto created = alaitake::sdk::Client::Create();
    if (!created) return Report(created.GetError());
    auto client = std::move(created).Value();
    alaitake::api::ModelLoadRequest load;
    load.modelId = "local";
    load.checkpointPath = checkpoint;
    load.tokenizerPath = tokenizer;
    const auto loaded = client.LoadModel(load);
    if (!loaded) return Report(loaded);
    if (serve) {
        alaitake::api::HttpServer server(client.NativeRuntime());
        const auto started = server.Start();
        if (!started) return Report(started);
        std::cout << "Serving at " << server.BaseUrl() << ". Press Enter to stop.\n";
        std::string line;
        std::getline(std::cin, line);
        server.Stop();
        return 0;
    }
    alaitake::api::GenerationRequest request;
    request.prompt = prompt;
    alaitake::api::StreamCallbacks callbacks;
    callbacks.onToken = [](const auto& token) {
        std::cout << token.text << std::flush;
        return alaitake::api::Error::Ok();
    };
    const auto result = client.Generate(request, callbacks);
    if (!result) return Report(result.GetError());
    std::cout << '\n';
    return 0;
}

int Remote(const std::string& url, const std::string& prompt) {
    alaitake::sdk::RemoteConfiguration config;
    config.baseUrl = url;
    auto created = alaitake::sdk::RemoteClient::Create(config);
    if (!created) return Report(created.GetError());
    auto client = std::move(created).Value();
    alaitake::api::GenerationRequest request;
    request.prompt = prompt;
    alaitake::api::StreamCallbacks callbacks;
    callbacks.onToken = [](const auto& token) {
        std::cout << token.text << std::flush;
        return alaitake::api::Error::Ok();
    };
    const auto result = client.StreamGenerate(request, callbacks);
    if (!result) return Report(result.GetError());
    std::cout << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::string(argv[1]) == "local")
        return Local(argv[2], argv[3], argv[4], false);
    if (argc == 4 && std::string(argv[1]) == "serve")
        return Local(argv[2], argv[3], {}, true);
    if (argc == 4 && std::string(argv[1]) == "remote")
        return Remote(argv[2], argv[3]);
    std::cerr << "Usage:\n  SdkExample local CHECKPOINT TOKENIZER PROMPT\n"
                 "  SdkExample serve CHECKPOINT TOKENIZER\n"
                 "  SdkExample remote HTTP_URL PROMPT\n";
    return 2;
}
