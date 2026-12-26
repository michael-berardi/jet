# Jet

Local LLM inference for Apple silicon at 186 tokens per second: 2.7× stock llama.cpp, from an 8.1 MB install.

**8.6× faster code refactoring** than stock llama.cpp. **22.5% more 4-way throughput** than stock Splash. **Ready in 6 seconds** with a 14.5 GB model. No Python, no Node, no runtime to manage.

[Website](https://paretocybernetics.com/projects/jet/) · [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) · [Updates](docs/updates.md) · [Releases](https://github.com/michael-berardi/jet/releases) · [Changelog](CHANGELOG.md)

Jet is a native [Clack](https://github.com/michael-berardi/clack) program with its own Metal 4 kernels, built for one model architecture: Qwen4-35B-A3B. It speaks the OpenAI and Anthropic APIs, so the tools you already use connect by changing one URL.

## Benchmarks

Apple M5 Max, 32-core GPU, 36 GB memory. Same target model, 32,768-token context, 8 slots, greedy decoding, reasoning off:

| Workload | Jet 0.1.0 | Splash 1.9.0 | llama.cpp 1.2.0 |
|---|---:|---:|---:|
| Prose, one stream | **186 tok/s** | 173.4 tok/s | 69.0 tok/s |
| Python, one stream | **239 tok/s** | 210 tok/s | 69.0 tok/s |
| Code refactor | **611 tok/s** | 579 tok/s | 71.1 tok/s |
| 4 streams, total | **446 tok/s** | 364 tok/s | 154 tok/s |
| 8 streams, total | **660 tok/s** | 556 tok/s | 207 tok/s |
| Prefill, 3,283 tokens | **5,281 tok/s** | 4,636 tok/s | 1,503 tok/s |
| First token, short prompt | **38.5 ms** | 43.5 ms | 159 ms |
| Cold start | **6 s** | 12 s | 14 s |
| Installed size | **8.1 MB** | 322 MB | 23.3 MB |

Stock releases; each figure is the mean of three alternating rounds with fresh prompts. Jet and Splash draft with DFlash2; stock llama.cpp has no DFlash2 support and runs without a draft. [Full results and conditions](docs/benchmarks.md).

## Why Jet

- **Speculation without drift.** A DFlash2 draft tree and n-gram lookup propose tokens; the target model checks every one. Greedy output was bit-identical with drafting on and off in all 5 quality checks.
- **Fast under load.** Continuous batching runs every active stream in shared GPU passes and reads new prompts between decode steps.
- **Images included.** Add the Qwen4 vision projector to send images through the same API.
- **Tool calls and reasoning.** Both stream in the format your client expects.

## Install

You need an M5 or later Mac with macOS 26.4 or newer.

```sh
curl -fsSL https://raw.githubusercontent.com/michael-berardi/jet/main/install.sh | sh
```

The installer checks the release against its published SHA-256 before anything is installed. To build it yourself, see [Contributing](CONTRIBUTING.md).

## Quick start

Point Jet at a Qwen4-35B-A3B GGUF file you have downloaded:

```sh
jet serve -m /path/to/model.gguf --draft-model /path/to/draft.gguf
```

Then ask it something:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain mmap in two sentences."}],"stream":true}'
```

For one answer without a server:

```sh
jet run -m /path/to/model.gguf -p "Write a haiku about memory bandwidth."
```

Common llama-server flags work unchanged. Run `jet --help` for every option.

## Privacy

- Prompts, images and answers stay on your Mac. Jet has no telemetry and no account.
- The server listens only on your own machine unless you change the host.
- One optional, anonymous update check asks GitHub for the latest release, at most once a day.
- Turn it off with `JET_NO_UPDATE_CHECK=1`. Details: [PRIVACY.md](PRIVACY.md).

## License

[Apache-2.0](LICENSE). Third-party credits are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Made by [Pareto Cybernetics](https://paretocybernetics.com/projects/jet/).
