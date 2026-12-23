# Alaitake — Development Stages

This document defines the stages required to build Alaitake from an empty repository into an independently developed, general-purpose, multimodal AI system.

Alaitake provides the model platform and its public interfaces. A separate
Agent consumes the Native API, HTTP API, or C++ SDK and owns the user
experience, including interfaces, conversation history, configuration, memory,
personality, skills, tools, planning, and external integrations.

Stages are sequential where dependencies require it. A stage is complete only when its deliverables work, its tests pass, and its exit criteria are satisfied. Creating files or interfaces without functional implementations does not count as completion.

## Stage 01 — Project Foundation

Establish a reliable C++ development environment and a buildable project structure.

**Work**
- Configure the root CMake project and compiler requirements.
- Establish consistent C++ standards, warnings, build configurations, and platform detection.
- Configure the Engine-independent project modules and their CMake targets.
- Establish the `External/` dependency policy and dependency management.
- Configure logging, error handling, assertions, and basic utilities.
- Create the initial test infrastructure.
- Document build and development procedures.

**Completion criteria**
- The entire project configures and builds successfully.
- Tests can be built and executed.
- The project builds on supported Linux x86-64 and Android ARM64 environments.
- No Python implementation or runtime dependency is introduced.

## Stage 02 — Numerical Computing Foundation

Build the numerical foundation required by neural networks.

**Work**
- Implement tensor representation and memory management.
- Implement tensor shapes, strides, indexing, and data types.
- Implement essential mathematical operations.
- Implement matrix multiplication and vector operations.
- Implement numerical stability utilities.
- Establish CPU execution as the baseline.
- Investigate optional hardware acceleration without making it mandatory.

**Completion criteria**
- Core tensor operations produce correct results.
- Numerical tests cover normal, boundary, and invalid inputs.
- Memory ownership and allocation behavior are tested.
- CPU operations work on supported architectures.

## Stage 03 — Automatic Differentiation and Optimization

Build the mechanisms that allow the model to learn.

**Work**
- Implement computational graphs or an equivalent differentiation system.
- Implement forward and backward operations.
- Implement gradient accumulation and zeroing.
- Implement gradient validation and numerical checks.
- Implement initial optimization algorithms, including AdamW.
- Implement gradient clipping and learning-rate scheduling.

**Completion criteria**
- Gradients match numerical finite-difference checks within defined tolerances.
- A small mathematical model can be trained successfully.
- Optimizers update parameters correctly.
- Training behavior is deterministic when configured to be.

## Stage 04 — Tokenization and Vocabulary

Develop Alaitake's independent text-processing foundation.

**Work**
- Define the initial vocabulary representation.
- Implement token-to-ID and ID-to-token mappings.
- Implement the selected tokenizer algorithm.
- Implement text encoding and decoding.
- Define special tokens and their behavior.
- Implement vocabulary serialization and loading.
- Build tokenizer training and inspection tools.

**Completion criteria**
- A vocabulary can be generated, saved, and loaded.
- Encoding and decoding work correctly.
- Unknown and special tokens are handled consistently.
- Tokenization tests cover multilingual text, punctuation, and edge cases.

## Stage 05 — Core Model Architecture

Implement the initial Alaitake neural network architecture.

**Work**
- Define model configuration and parameter structures.
- Implement token embeddings and positional information.
- Implement normalization.
- Implement causal self-attention.
- Implement feed-forward networks.
- Implement residual connections.
- Implement Transformer blocks and the Transformer stack.
- Implement output projection and logits.
- Compose the components into `AlaitakeModel`.

**Completion criteria**
- The model executes a complete forward pass.
- Causal attention prevents access to future tokens.
- Tensor dimensions and parameter counts match the model configuration.
- Forward-pass tests cover multiple sequence lengths and configurations.

## Stage 06 — Model Training Pipeline

Build the complete pipeline for training Alaitake from independently prepared data.

**Work**
- Implement dataset loading and preprocessing.
- Implement text batching and sequence construction.
- Implement data shuffling and sampling.
- Implement training and validation splits.
- Implement next-token prediction and the training loss.
- Connect automatic differentiation and optimizers.
- Implement checkpoint saving and recovery.
- Implement training metrics and logging.
- Establish dataset provenance, licensing, and quality requirements.

**Completion criteria**
- A small model can complete an end-to-end training run.
- Training loss can be measured and validation loss reported.
- Checkpoints can be saved and restored.
- Interrupted training can resume correctly.
- Data processing and training are reproducible under controlled settings.

## Stage 07 — First Trained Model: Alaitake-0

Prove that the architecture can learn language.

**Work**
- Prepare a small, documented training dataset.
- Configure a manageable initial model.
- Train the model from random initialization.
- Monitor training and validation behavior.
- Diagnose numerical instability, overfitting, and data problems.
- Evaluate generated text and next-token predictions.

**Completion criteria**
- Alaitake-0 is trained without importing third-party pretrained weights.
- Its checkpoint loads successfully.
- It generates text through the inference path.
- Training and evaluation results are documented.

Alaitake-0 is an architectural proof of concept, not a finished general-purpose assistant.

## Stage 08 — Inference Runtime

Build an independent runtime that can load and execute trained models without requiring the training system.

**Work**
- Implement model configuration and checkpoint loading.
- Implement inference execution.
- Implement autoregressive token generation.
- Implement sampling strategies.
- Implement context-window management.
- Implement key-value caching where appropriate.
- Implement memory management and inference limits.
- Investigate quantization and optimized CPU execution.

**Completion criteria**
- A trained checkpoint loads independently of the training pipeline.
- The runtime generates text correctly.
- Generation supports configurable parameters and stopping conditions.
- CPU inference works on supported platforms.
- Memory consumption and performance can be measured.

## Stage 09 — Public API and SDK

Expose Alaitake's capabilities through stable interfaces.

**Work**
- Define the public native C++ API.
- Implement model loading and lifecycle management through the API.
- Implement text generation and streaming responses.
- Define request, response, error, and configuration structures.
- Implement the versioned HTTP API.
- Implement SSE-based response streaming.
- Create the C++ SDK and usage examples.
- Document API compatibility and versioning.

**Completion criteria**
- An external C++ application can load and use Alaitake without accessing internal model classes.
- An external application can communicate through HTTP.
- Streaming responses work correctly.
- API errors are handled consistently.
- A standalone example application can use the SDK.

## Stage 10 — General-Purpose Language Capability

Develop the first practical general-purpose Alaitake model.

**Status**

Instruction tuning and a small synthetic benchmark are implemented. The pilot
does not yet satisfy the practical capability criteria. See the
[Stage 10 pilot results](../../Experiments/Results/Stage10-pilot.md).

**Work**
- Expand and improve the training dataset.
- Scale model architecture and training where resources permit.
- Improve data quality and multilingual coverage.
- Implement instruction fine-tuning using Alaitake's own pretrained weights.
- Develop conversational behavior and instruction following.
- Evaluate reasoning, mathematics, coding, factuality, and language capabilities.
- Establish safety evaluation and mitigation procedures.

**Completion criteria**
- The model demonstrates measurable improvements over Alaitake-0.
- It follows a defined range of user instructions.
- Its performance is evaluated against documented benchmarks.
- Known limitations are recorded rather than hidden.
- The model can support practical general-purpose language tasks through the public interfaces.

## Stage 11 — Performance and Reliability

Improve the system's efficiency and operational stability.

**Status**

The x86-64 implementation and validation are documented in
[Performance and reliability](../Runtime/PerformanceReliability.md).
Native ARM64 benchmarking remains outstanding.

**Work**
- Profile training and inference.
- Optimize tensor operations and memory usage.
- Improve CPU execution.
- Implement and validate quantized model formats.
- Reduce unnecessary allocations and copying.
- Improve checkpoint reliability.
- Test long-running sessions and resource limits.
- Benchmark ARM64 and x86-64 separately.

**Completion criteria**
- Performance improvements are supported by benchmarks.
- Quantized models retain acceptable measured quality.
- Memory usage is documented.
- Runtime stability is demonstrated under sustained workloads.

## Stage 12 — Image Understanding and Generation

Expand Alaitake beyond text.

**Work**
- Research and define an independently developed visual architecture.
- Implement image preprocessing and representation.
- Implement visual encoding and integration with the language model.
- Develop image-understanding training pipelines.
- Develop an image-generation architecture and training pipeline.
- Define multimodal data formats and evaluation methods.

**Completion criteria**
- Alaitake can process and interpret images.
- Image-generation capabilities work through a defined interface.
- Visual capabilities have separate evaluation results.
- Image functionality integrates with the existing runtime and API.

## Stage 13 — Audio Understanding and Generation

Introduce speech and audio capabilities.

**Work**
- Implement audio preprocessing and representation.
- Develop speech-to-text capabilities.
- Develop text-to-speech capabilities.
- Implement audio input and output processing.
- Integrate audio capabilities with the model and runtime.
- Define streaming and latency requirements.
- Evaluate transcription and speech-generation quality.

**Completion criteria**
- Alaitake can process supported audio inputs.
- Speech transcription works through the API.
- Speech generation produces usable audio.
- Audio capabilities are available to external applications through the public interfaces.

## Stage 14 — Multimodal Integration

Unify the language, vision, and audio capabilities.

**Work**
- Define a consistent multimodal request and response format.
- Integrate text, image, and audio processing.
- Support multimodal conversation context in public requests and Runtime processing.
- Implement modality-specific runtime management.
- Extend the public API and SDK.
- Evaluate interactions involving multiple modalities.

**Completion criteria**
- The runtime can handle supported combinations of text, image, and audio.
- Multimodal conversations maintain coherent context.
- Applications can access these capabilities through the public API.
- Modality integration is tested independently and together.

## Stage 15 — Packaging, Integration, and Distribution

Prepare Alaitake for distribution and integration with external applications.

**Work**
- Extend the API and SDK for model and resource management where needed.
- Provide integration examples for external applications and Agents.
- Package the runtime, SDK, and supported model formats.
- Establish release and compatibility procedures.
- Document installation and operation.

**Completion criteria**
- External applications can use the packaged API and SDK independently of development tools.
- Installation and model setup are documented.
- Supported builds can be reproduced.
- Release packages pass installation and runtime tests.

---

## Development Rules

1. Complete the current stage's exit criteria before treating the next stage as started.
2. Do not implement future capabilities prematurely unless they are necessary for the current stage.
3. Keep training, inference, API, and SDK independently testable.
4. All implementation code must remain C++.
5. Do not use third-party pretrained foundation-model weights as the basis of Alaitake.
6. External libraries may be evaluated for infrastructure and numerical computing, but their role and licensing must be documented.
7. Every major component must have functional tests, not merely placeholder files.
8. Keep documentation synchronized with actual implementation.
9. Record architectural changes and important technical decisions.
10. Do not claim a capability is complete until it has been implemented and verified.

## Project Completion

Alaitake's first major completion milestone is **Stage 10**: an independently initialized, trained, evaluated, general-purpose language model with a working inference runtime, public API, and C++ SDK.

Stages 12–14 extend that foundation into a multimodal system. Stage 15 prepares the system for practical distribution and external application integration.

The project is considered complete only relative to its declared release scope. Each release must state which capabilities are implemented, tested, supported, and still experimental.
