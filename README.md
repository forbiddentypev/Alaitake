# Alaitake

Alaitake is an independently developed, general-purpose foundation language model
implemented in C++.

## Status

**Stage 01 — Project Foundation.**

The repository currently provides a buildable C++20/CMake baseline with:

- A dependency-free `Core` foundation: platform/build detection, logging,
  explicit status/error handling, and debug assertions.
- A diagnostic `Sandbox` executable.
- Automated tests registered with CTest.

The Model, Training, Runtime, API, CLI, SDK, Audio, and Evaluation subsystems are
not implemented yet. See `Documentation/Development/Stages.md` for the roadmap.

## Build and Run

```bash
cmake -S . -B build
cmake --build build -j
./build/bin/Sandbox
ctest --test-dir build --output-on-failure
```

See `Documentation/Development/Build.md` for build options, platform notes, and the
dependency policy.

## Documentation

- `Documentation/Architecture.md` — system architecture
- `Documentation/Development/Stages.md` — development stages
- `Documentation/Development/Build.md` — build and development procedures
- `AGENTS.md` — development instructions

## License

See `LICENSE`.
