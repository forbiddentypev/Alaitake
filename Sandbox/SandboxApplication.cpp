#include "Sandbox/SandboxApplication.h"

#include "Alaitake/API/Runtime.h"
#include "Core/Platform.h"
#include "Core/Status.h"

#include <iostream>
#include <string>

namespace alaitake {

SandboxApplication::SandboxApplication()
    : mLogger(std::cout, LogLevel::Info) {}

int SandboxApplication::Run() {
    mLogger.Info("Alaitake Sandbox");
    mLogger.Info("Platform: " + PlatformSummary());
    mLogger.Info(std::string("Language standard: ") + std::string(CppStandardName()));

    const Status foundationStatus = Status::Ok();
    if (!foundationStatus) {
        mLogger.Error("Core foundation check failed: " + foundationStatus.ToString());
        return 1;
    }

    auto runtime = api::Runtime::Create();
    if (!runtime) {
        mLogger.Error("Public API initialization failed: " + runtime.GetError().ToString());
        return 1;
    }
    mLogger.Info("Native API version: " + runtime.Value().GetStatus().apiVersion);
    mLogger.Info("No model loaded. Use SdkExample to load a checkpoint and tokenizer.");
    mLogger.Info("CLI, Audio, and Evaluation remain future work.");
    return 0;
}

}  // namespace alaitake
