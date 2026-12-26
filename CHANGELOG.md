# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## [0.1.0] - 2026-12-26

First release.

- **Engine:** native Clack host and Metal 4 kernels for M5 and later Macs, with continuous batching and reuse of earlier conversation state.
- **Model:** Qwen4-35B-A3B from GGUF files, with quantized weights repacked on the GPU at load.
- **Speculative decoding:** DFlash2 draft trees combined with 3-gram suffix lookup. The target model verifies every proposed token.
- **Vision:** image input through the Qwen4 vision projector.
- **Server:** OpenAI-compatible chat and text completions and the Anthropic Messages API, with SSE streaming, tool calls and reasoning. Common `llama-server` flags are accepted.
- **Command line:** `jet serve`, `jet run` and `jet inspect`.
- **Updates:** Update Contract v1, with an anonymous daily check that can be turned off, checksum-verified installs and opt-in automatic updates.

[0.1.0]: https://github.com/michael-berardi/jet/releases/tag/v0.1.0
