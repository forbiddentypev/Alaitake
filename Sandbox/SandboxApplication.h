#pragma once

#include "Core/Log.h"

namespace alaitake {

// Standalone development application used to verify the integrated system.
// At Stage 01 it reports platform diagnostics and exercises Core facilities.
class SandboxApplication {
public:
    SandboxApplication();

    int Run();

private:
    Logger mLogger;
};

}  // namespace alaitake
