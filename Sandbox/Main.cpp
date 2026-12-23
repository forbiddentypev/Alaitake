#include "Sandbox/SandboxApplication.h"

#include <exception>
#include <iostream>

int main() {
    try {
        alaitake::SandboxApplication application;
        return application.Run();
    } catch (const std::exception& exception) {
        std::cerr << "Fatal error: " << exception.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "Fatal error: unknown exception\n";
        return 1;
    }
}
