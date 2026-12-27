# Jet

Run Qwen4-35B-A3B locally on an M5 Mac. The engine and Metal library take 8.1 MB. No Python or Node required.

**Jet 0.2.0 more than doubled throughput with `repeat_penalty=1.1`.** Greedy decoding went from 75.9 to 174.4 tokens per second on an M5 Max, with identical output.

[Website](https://paretocybernetics.com/projects/jet/) · [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) · [Updates](docs/updates.md) · [Releases](https://github.com/michael-berardi/jet/releases) · [Changelog](CHANGELOG.md)

Jet is a native [Clack](https://github.com/michael-berardi/clack) program with its own Metal 4 kernels, built for one model architecture: Qwen4-35B-A3B. It speaks the OpenAI and Anthropic APIs, so the tools you already use connect by changing one URL.

## Benchmarks

On December 27, 2026 we ran Jet 0.2.0 three times on one M5 Max. The Splash and llama.cpp columns reuse the December 26 stock results. These are reference values, not matched speedups: the same Mac, model, 32,768 context setting and eight slots, but the original prompts were not saved. Jet and Splash used DFlash2; llama.cpp ran without a draft.

| Workload | Jet 0.2.0 | Splash 1.9.0 (saved) | llama.cpp 1.2.0 (saved) |
|---|---:|---:|---:|
| Prose, tok/s | 163.2 | 173.4 | 69.0 |
| Rust, tok/s | 247.6 | 205.0 | 69.3 |
| Python, tok/s | 291.1 | 210.0 | 69.0 |
| Rust refactor, tok/s | 649.9 | 579.0 | 71.1 |
| Four streams total, tok/s | 352.5 | 364.0 | 154.0 |
| Eight streams total, tok/s | 476.4 | 556.0 | 207.0 |
| Prompt (~3.3k), tok/s | 5,191.1 | 4,636.0 | 1,503.0 |
| Prompt (~6.8k), tok/s | 5,119.2 | 4,579.0 | Context limit |
| First text, ms | 41.2 | 43.5 | 159.0 |
| Process to ready, s | 7.3 | 12.0 | 14.0 |
| Install excluding models, MB | 8.1 | 322.0 | 23.3 |

The Rust rename repeats much of its input, so it benefits from lookup. For new text, see prose. The 2.3× gain above comes from a separate, matched version test with two slots. [Full results and conditions](docs/benchmarks.md).

## Why Jet

- **Speculation without drift.** A DFlash2 draft tree and n-gram lookup propose tokens; the target model checks every one. Greedy output was bit-identical with drafting on and off in all three release checks.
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
