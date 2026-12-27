# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## [0.2.0] - 2026-12-27

- **GPU sampling & full DFlash2 coverage:** moved `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, and pure `top_p` (`top_k = 0`) onto the GPU so clients using standard sampling presets keep DFlash2 speculative decoding active instead of falling back to CPU logits reads (1.77× the throughput with `min_p`, 2.06× with `top_k = 0`, and 2.30× with greedy `repeat_penalty=1.1`, from 75.9 to 174.4 tok/s with identical output). See the [version comparison and stock benchmarks](docs/benchmarks.md).
- **Multi-turn speculative decoding:** snapshotted the DFlash2 2,048-token context KV ring (and QSA indexer tail) on `save()`/`restore()`, recovering full DFlash2 acceptance (+34% tokens/pass) on resumed conversations after long replies.
- **Memory & long-context scaling:** shrank QSA `index_history` from `O(ctx)` (84 MB/slot at 32k, 336 MB/slot at 128k) to a 19-row ping-pong tail buffer (97 KB/slot, ~591 MB net saved at `-c 32768 -np 8` and ~2.61 GB at `-c 131072 -np 8`); decoupled prefill chunk sizing from `max_ctx` on dense prompts (+11–21% faster prefill at 128k–256k ctx); fixed `jet run` to allocate 1 slot instead of 8 (~3.4 GB saved at 32k, ~10.5 GB at 128k); added startup GPU working-set advisory check.
- **Speculative decoding & dispatch efficiency:** prevented DFlash2 from starving strong n-gram suffix matches (`graft_priority`, up to 15 tokens on ≥5-gram matches, 16-entry recency window); calibrated concave MoE marginal row cost in `worth_verifying()` (+21.9% tokens/pass on code refactor, +30.4% tokens/pass on concurrent decode); skipped redundant `idx_q` work below the 2,048-token sparse threshold and redundant `counts` zeroing on packed decode.
- **Server API:** added `POST /v1/messages/count_tokens`, `POST /tokenize`, `frequency_penalty`, `presence_penalty`, and opt-in HTTP/1.1 `Connection: keep-alive` for non-streaming endpoints.

## [0.1.0] - 2026-12-26

First release.

- **Engine:** native Clack host and Metal 4 kernels for M5 and later Macs, with continuous batching and reuse of earlier conversation state.
- **Model:** Qwen4-35B-A3B from GGUF files, with quantized weights repacked on the GPU at load.
- **Speculative decoding:** DFlash2 draft trees combined with 3-gram suffix lookup. The target model verifies every proposed token.
- **Vision:** image input through the Qwen4 vision projector.
- **Server:** OpenAI-compatible chat and text completions and the Anthropic Messages API, with SSE streaming, tool calls and reasoning. Common `llama-server` flags are accepted.
- **Command line:** `jet serve`, `jet run` and `jet inspect`.
- **Updates:** Update Contract v1, with an anonymous daily check that can be turned off, checksum-verified installs and opt-in automatic updates.

[0.2.0]: https://github.com/michael-berardi/jet/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/michael-berardi/jet/releases/tag/v0.1.0
