#pragma once

#include "Core/Log.h"

namespace alaitake {

// Standalone development application used to verify the integrated system.
// Reports platform diagnostics and the current subsystem readiness status.
class SandboxApplication {
public:
    SandboxApplication();

    int Run();

private:
    Logger mLogger;
};

}  // namespace alaitake
