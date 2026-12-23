#include "Sandbox/SandboxApplication.h"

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

    mLogger.Info("Model, training pipeline, checkpoints, Runtime, and native tools: ready");
    mLogger.Info("Remaining API, CLI, and SDK subsystems are not implemented yet.");
    return 0;
}

}  // namespace alaitake
