# External Dependencies

This directory is reserved for third-party source code or build integration that has
been explicitly justified under Alaitake's dependency policy.

No third-party dependency is currently vendored or required. Alaitake builds with
CMake, a C++20 compiler, and the C++ standard library.

Before adding a dependency, follow the policy in
`Documentation/Development/Build.md`: document the problem it solves, platform
compatibility, license, maintenance requirements, and why a native implementation is
not preferable. Never introduce prohibited languages or runtimes through a dependency.
