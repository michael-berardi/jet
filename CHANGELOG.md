# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## [0.3.0] - 2026-12-27

- **Fused Metal 4 decode & draft kernels:** added a K-split fused full-vocab Q6_K LM head + greedy argmax (`jet_tgemm_q6_k_argmax_partial` + `jet_argmax_partials`, eliminating 15–60 MiB of fp32 logits DRAM traffic per greedy decode pass), fused packed Q4_0 draft FFN gate+up+SwiGLU (`jet_dflash_tgate_up_swiglu_q4_0`), coalesced strided draft RMSNorm, raised fused MoE router+route limit (`ROUTER_ROWS` 16 → 64), dropped redundant MoE parameter rebinds, fixed `jet_dflash_ctx_kv_store` threadgroup width (`128 → 32`), skipped final-layer QSA/MoE work on intermediate prefill chunks, and coalesced multi-stream greedy argmax.
- **Multi-stream speculative tuning:** tuned regime-aware verification (`worth_verifying`) and multi-stream draft block sizing (`8` at 4 streams, `6` at 8 streams) with gated n-gram grafting — lifting 4-stream total throughput +10.8% (`352.5 → 390.5 tok/s`), 8-stream +8.7% (`476.4 → 517.9 tok/s`), Rust +9.8% (`247.6 → 271.9 tok/s`), Python +5.8% (`291.1 → 308.0 tok/s`), prose +4.6% (`163.2 → 170.7 tok/s`), Rust refactor +4.6% (`649.9 → 680.1 tok/s`), and prefill +3.9–4.5% (`5,392 tok/s`).
- **Private GPU state & inline blit snapshots:** fixed multi-turn prompt snapshots on Private Metal buffers by replacing CPU `m4_copy`/`m4_zero` with inline GPU `copyFromBuffer:`/`fillBuffer:` blits inside the active command buffer (avoiding macOS weight unwiring), added a shared immutable `zero_state` buffer, and moved GPU-only slot, scratch, and draft buffers to `MTLResourceStorageModePrivate`.
- **29% faster startup (`7.3 s → 5.2 s`):** replaced heap-copying GGUF reads and per-chunk OS thread spawns with zero-copy GCD parallel `pread` + `F_RDAHEAD`, removed eager single-threaded CPU `memset` on demand-zeroed Shared buffers, and added parallel Metal PSO precompilation (dropping 5 unused PSOs).
- **Correctness & observability:** clamped draft verification windows at the 512-token split-K and 2,052-token sparse QSA transitions (verified by `tests/draft_parity.sh` over 2,112 tokens), and switched request logging to per-request tokens/pass.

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

[0.3.0]: https://github.com/michael-berardi/jet/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/michael-berardi/jet/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/michael-berardi/jet/releases/tag/v0.1.0
