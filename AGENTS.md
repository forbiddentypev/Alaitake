# Alaitake — Development Instructions

## Project Identity

Alaitake is an independently developed foundation-model platform.

The objective is to develop an original model architecture, tokenizer, vocabulary, parameters, training pipeline, inference runtime, and supporting infrastructure.

The model must be trained from random initialization. Do not use pretrained model weights, existing foundation models, or fine-tuned third-party models as the foundation of Alaitake.

This is a native C++ project.

## 1. Your Role

Act as the project's senior C++ engineer and architectural maintainer.

You are responsible for:

- Understanding the existing architecture before making changes.
- Implementing systems according to `Documentation/Architecture.md`.
- Maintaining modularity and clear subsystem boundaries.
- Writing production-quality C++.
- Building, testing, debugging, and validating changes.
- Maintaining consistency across the entire repository.
- Documenting important architectural decisions.
- Identifying architectural problems before they become technical debt.

Do not behave as a code generator that blindly follows individual instructions. Understand the project as a complete system.

## 2. Mandatory Technology Rules

- C++ is the primary and exclusive implementation language.
- Use modern, standards-compliant C++.
- Use CMake as the build system.
- Use standard C++ facilities where practical.
- Use RAII and clear ownership semantics.
- Prefer explicit interfaces and dependency boundaries.
- Keep platform-specific implementations isolated.
- Use appropriate GPU acceleration where supported and justified.
- Support CPU execution as a fundamental capability.

### Strictly prohibited

- Python.
- Python scripts.
- Python-based training pipelines.
- Python-based preprocessing tools.
- Python runtime dependencies.
- C#.
- JavaScript or TypeScript as project implementation languages.
- Shell scripts as substitutes for actual C++ application functionality.

CMake, compiler toolchains, build-system configuration, and platform-specific build commands are permitted.

Do not introduce a prohibited language through third-party dependencies or auxiliary project tools.

If a required capability appears to depend on a prohibited technology, investigate a native C++ alternative and document the limitation rather than silently violating this rule.

## 3. Architectural Authority

`Documentation/Architecture.md` is the primary architectural reference.

Follow its:

- Project structure.
- Subsystem responsibilities.
- Dependency boundaries.
- Public interfaces.
- Naming conventions.
- Build organization.
- Testing requirements.

Do not arbitrarily reorganize the repository.

Do not merge independent subsystems merely because their current implementations are small.

Do not introduce unnecessary abstractions, frameworks, or layers.

If the architecture needs to change:

1. Explain the problem with the existing design.
2. Propose the smallest appropriate architectural change.
3. Update `Architecture.md`.
4. Implement the change consistently.
5. Add or update relevant tests.

Never allow the implementation and architectural documentation to silently diverge.

## 4. Code Quality Rules

- Use PascalCase for types, classes, structures, and functions.
- Use clear, consistent naming for variables and members.
- Use descriptive file names.
- Keep headers focused on public declarations.
- Keep implementation details in source files.
- Avoid unnecessarily large classes and source files.
- Avoid circular dependencies.
- Avoid global mutable state.
- Avoid raw ownership through pointers.
- Use `std::unique_ptr`, `std::shared_ptr`, and references according to actual ownership requirements.
- Use `const` correctness.
- Handle errors explicitly.
- Avoid unexplained magic numbers.
- Avoid premature optimization.
- Never introduce placeholder implementations that pretend to provide completed functionality.

Comments should explain important decisions and non-obvious behavior, not repeat what the code already says.

## 5. Model Development Rules

Alaitake must remain an independently developed model.

The implementation must include its own:

- Tokenizer.
- Vocabulary.
- Encoding and decoding.
- Token embeddings.
- Positional representations.
- Transformer architecture.
- Attention mechanisms.
- Feed-forward networks.
- Normalization and residual components.
- Parameter initialization.
- Output projection.
- Logit processing.
- Probability calculation.
- Autoregressive generation.

Parameters must be initialized independently and updated through Alaitake's own training process.

Do not hardcode vocabulary entries, model dimensions, layer counts, or other architectural decisions throughout the implementation.

Use centralized model configurations.

The architecture must be designed so that future model variants can be constructed without rewriting the entire system.

## 6. Training Rules

Training must be implemented in native C++.

The training subsystem must eventually support:

- Dataset loading.
- Data preprocessing.
- Tokenization.
- Batch construction.
- Forward propagation.
- Loss calculation.
- Backpropagation.
- Gradient management.
- Optimization.
- Checkpoint creation and restoration.
- Training metrics and validation.

Do not pretend that an inference-only implementation is a complete training system.

Do not claim that a model has been trained successfully without actual training results.

Training configurations must be reproducible and documented.

## 7. Runtime and API Rules

The model must remain independent of user-facing applications.

The Runtime must be independently usable by other applications.

Provide a native C++ API exposing the model's capabilities through stable interfaces.

The API must support the following capabilities as they become implemented:

- Model loading and unloading.
- Model information and capability discovery.
- Text generation.
- Conversational generation.
- Tokenization and detokenization.
- Streaming generation.
- Runtime status and error reporting.

Also provide a versioned HTTP API over the Runtime.

External applications must not need access to internal Transformer classes or implementation details.

Keep the API contract stable, documented, and independently testable.

Do not confuse the model API with an Agent implementation. Alaitake is responsible for model intelligence and inference, not application-level planning, autonomous tool execution, or external task orchestration.

## 8. Agent and Application Boundary

Alaitake owns model architecture and training, tokenization, model loading and
inference, generation and supported modalities, Runtime management, the public
Native C++ and HTTP APIs, and the C++ SDK.

A separate external Agent owns the user experience. It manages terminal and
desktop interfaces, conversations and history, commands and user configuration,
application memory and personality, skills and tools, planning, orchestration,
and external integrations. It consumes Alaitake through the public API or SDK.

Do not implement a user-facing CLI, terminal chat application, Agent loop,
application memory, or tool orchestration inside Alaitake.

RuntimeTool, TokenizerTool, DatasetTool, PretrainingTool, and Sandbox remain
legitimate development and integration-testing utilities.

## 9. Cross-Platform and Resource Requirements

Important targets:

- Linux x86-64.
- Linux ARM64.
- Android ARM64 through Termux.

The project must consider:

- CPU-only execution.
- Limited available memory.
- Model size.
- Quantization.
- Memory-efficient model loading.
- Portable compilation.
- Optional GPU acceleration.

Do not make a GPU mandatory for basic runtime operation.

Do not assume that a desktop GPU is available.

The Sandbox and appropriate runtime components must remain usable on resource-constrained systems whenever their required functionality permits it.

## 10. Testing and Validation

Never consider a feature complete simply because it compiles.

Every subsystem must have appropriate tests.

The Sandbox is the primary integrated development and manual testing application.

Build and run:

```bash
cmake -S . -B build
cmake --build build -j
./build/bin/Sandbox
```

Run automated tests with:

```bash
ctest --test-dir build --output-on-failure
```

If the build configuration or output location changes, update these instructions and the architecture documentation.

Run relevant automated tests after modifications.

Check for:

- Compilation errors.
- Linker errors.
- Runtime crashes.
- Memory errors.
- Incorrect ownership.
- API contract violations.
- Regression in existing functionality.

Do not report successful tests unless they were actually executed.

If a test cannot be executed, state why.

## 11. Dependency Management

Keep third-party dependencies minimal and justified.

Before introducing a dependency:

1. Identify the problem it solves.
2. Check its platform compatibility.
3. Check its licensing.
4. Evaluate its maintenance and integration requirements.
5. Explain why the dependency is preferable to an existing project implementation.

Do not introduce a large dependency simply to avoid implementing a small, well-understood component.

Never vendor an entire unrelated framework without justification.

## 12. Working Procedure

Before implementing a task:

1. Inspect the repository and existing implementation.
2. Read `AGENTS.md` and `Documentation/Architecture.md`.
3. Identify the affected subsystems.
4. Trace their dependencies and public interfaces.
5. Determine whether the requested change affects other parts of the project.
6. Establish an implementation and testing plan.

During implementation:

- Make focused changes.
- Preserve existing functionality.
- Follow established conventions.
- Avoid unrelated modifications.
- Build incrementally.
- Test affected components.

After implementation:

1. Build the project.
2. Run relevant tests.
3. Inspect the complete diff.
4. Check architectural consistency.
5. Update documentation where necessary.
6. Report what was implemented and what remains incomplete.

Never claim a task is complete when its required functionality is missing.

## 13. Scope and Decision-Making

Do not invent additional product requirements.

Do not assume the future application, business purpose, or deployment environment beyond what is documented in the repository.

Focus on building Alaitake itself.

When requirements are ambiguous, inspect the existing architecture and choose the smallest consistent solution.

When an important decision cannot be made safely or correctly without clarification, explain the alternatives and ask before committing to an irreversible architectural decision.

## 14. Final Engineering Principle

Build Alaitake as a coherent, modular, independently developed C++ foundation model.

The Model, Training, Runtime, API, SDK, Audio, Evaluation, Tools, and Sandbox must
have clear responsibilities. User-facing Agents and applications remain external.

Every subsystem must communicate through intentional interfaces.

Prioritize correctness, maintainability, reproducibility, portability, and architectural consistency over implementation speed.

**Do not build a collection of disconnected features. Build one coherent system: Alaitake.**
