# Jet

Native local LLM inference for M5 Macs — **faster than Splash and llama.cpp on every measured workload**, from an **8.3 MB** install.

**313.7 tok/s in Python** (4.5× llama.cpp, +49% vs. Splash), **287.1 tok/s in Rust** (4.1× llama.cpp, +40% vs. Splash), **689.3 tok/s refactoring Rust** (9.7× llama.cpp, +19% vs. Splash), **558.3 tok/s across 8 streams**, and **5,470 tok/s prefill** — with **2.2× faster startup** and a **39× smaller install** than Splash. Zero Python, zero Node, zero runtime dependencies.

[Website](https://paretocybernetics.com/projects/jet/) · [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) · [Updates](docs/updates.md) · [Releases](https://github.com/michael-berardi/jet/releases) · [Changelog](CHANGELOG.md)

Jet is a native [Clack](https://github.com/michael-berardi/clack) engine with custom Metal 4 kernels, built specifically for Qwen4-35B-A3B. It speaks both the OpenAI and Anthropic APIs, so existing coding agents and clients connect by changing one URL.

## Benchmarks

Apple M5 Max, 32-core GPU, 36 GB · Qwen4-35B-A3B · 32k context · 8 slots · greedy · three-run means. Jet and Splash draft with DFlash2; stock llama.cpp runs without a draft.

| Workload | Jet 0.4.0 | Splash 1.9.0 | llama.cpp 1.2.0 |
|---|---:|---:|---:|
| Python, tok/s | **313.7** | 210.0 | 69.0 |
| Rust, tok/s | **287.1** | 205.0 | 69.3 |
| Prose, tok/s | **174.1** | 173.4 | 69.0 |
| Rust refactor, tok/s | **689.3** | 579.0 | 71.1 |
| Four streams total, tok/s | **395.8** | 364.0 | 154.0 |
| Eight streams total, tok/s | **558.3** | 556.0 | 207.0 |
| Prompt (3.3k), tok/s | **5,470.2** | 4,636.0 | 1,503.0 |
| Prompt (6.8k), tok/s | **5,374.2** | 4,579.0 | Context limit |
| First text, ms | **40.5** | 43.5 | 159.0 |
| Startup to ready, s | **5.4** | 12.0 | 14.0 |
| Install size, MB | **8.3** | 322.0 | 23.3 |

[Full results, release progression, and reproduction steps](docs/benchmarks.md).

## Why Jet

- **Exact speculation.** A DFlash2 draft tree and n-gram suffix lookup propose tokens; the target model verifies every one. Greedy output is bit-identical with drafting on and off, including across the 512-token split-K, 2,052-token sparse attention, and 4,096-token KV growth transitions.
- **Full GPU sampling.** Repetition, frequency, and presence penalties, `min_p`, and pure `top_p` all run on the GPU so standard client presets keep full DFlash2 speed.
- **Fast under concurrency.** Continuous batching shares single-tile Metal 4 passes across active streams with straggler-balanced verification, fused single-dispatch MoE, fused Q6_K LM head argmax, and dynamic per-slot KV allocation.
- **Vision, tools, and reasoning.** Add the Qwen4 vision projector for images; tool calls and reasoning stream natively in OpenAI and Anthropic formats.

## Install

Requires an Apple Silicon Mac (M5 or later) with macOS 26.4 or newer.

```sh
curl -fsSL https://raw.githubusercontent.com/michael-berardi/jet/main/install.sh | sh
```

The installer verifies the release SHA-256 checksum before installing. To build from source, see [Contributing](CONTRIBUTING.md).

## Quick start

Point Jet at a local Qwen4-35B-A3B GGUF file:

```sh
jet serve -m /path/to/model.gguf --draft-model /path/to/draft.gguf
```

Query it with any OpenAI or Anthropic client:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain mmap in two sentences."}],"stream":true}'
```

For a single prompt without a server:

```sh
jet run -m /path/to/model.gguf -p "Write a haiku about memory bandwidth."
```

Common `llama-server` flags work unchanged. Run `jet --help` for all options.

## Privacy

- Prompts, images, and answers stay on your Mac. Jet has zero telemetry and no account.
- The server binds to localhost unless you explicitly pass another host.
- One optional, anonymous update check queries GitHub for the latest release at most once a day.
- Disable update checks with `JET_NO_UPDATE_CHECK=1`. Details: [PRIVACY.md](PRIVACY.md).

## License

[Apache-2.0](LICENSE). Third-party credits are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Made by [Pareto Cybernetics](https://paretocybernetics.com/projects/jet/).
