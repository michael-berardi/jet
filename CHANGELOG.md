# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## [0.4.7] - 2027-01-02

- **Rebuilt with Clack 0.12.0**: no kernel, inference, or CLI behavior changes.

## [0.4.6] - 2027-01-02

- **Rebuilt with Clack 0.11.0**: no kernel, inference, or CLI behavior changes.

## [0.4.5] - 2027-01-01

- **Rebuilt with Clack 0.10.13**: fixes borrowed-view use-after-free in `splitn`/`rsplitn` and view-returning calls; no kernel, inference, or CLI behavior changes.

## [0.4.4] - 2026-12-29

- **Rebuilt with Clack 0.10.12**: no kernel, inference, or CLI behavior changes.

## [0.4.3] - 2026-12-29

- **Rebuilt with Clack 0.10.11**: no kernel, inference, or CLI behavior changes.
- **Fixed the minimum macOS version of the program**: it is now built for macOS 26.4, the version the README names, instead of the version of the build machine.

## [0.4.2] - 2026-12-28

- **Renamed macOS (Apple Silicon) release archive**: switched from `jet-v<ver>-darwin-arm64.tar.gz` to `jet-v<ver>-macos-arm64.tar.gz` across `install.sh`, `src/update.cl`, tests, and docs.

## [0.4.1] - 2026-12-28

- **Rebuilt with Clack 0.10.7**: recompiled the native Apple silicon binary with Clack 0.10.7 and Developer ID code signing/notarization, with no kernel, inference, or CLI behavior changes.

## [0.4.0] - 2026-12-27

- **Beats Splash 1.9.0 and llama.cpp 1.2.0 on all 11 benchmark metrics:** lifted 8-stream decode +7.8% (`517.9 → 558.3 tok/s`), Rust +5.6% (`271.9 → 287.1 tok/s`), prose +2.0% (`170.7 → 174.1 tok/s`), Python +1.9% (`308.0 → 313.7 tok/s`), Rust refactor +1.4% (`680.1 → 689.3 tok/s`), 4-stream +1.4% (`390.5 → 395.8 tok/s`), and prefill +1.5% (`5,391.9 → 5,470.2 tok/s`), with 100% bit-identical greedy parity.
- **Fused single-dispatch MoE & 64-thread K-split LM head:** wired `jet_tmoe_fused` for `rows <= 10` (replacing `gate_up_split`, `shared_down`, `down_split`, and `combine` with one dispatch across all 40 layers, eliminating 80 full-GPU barriers per pass), tightened `jet_tgemm_q6_k_argmax_partial` and `_batch` to 64 threads (2 simdgroups, 2 KB threadgroup memory instead of 6 KB), added native `R=32` shared expert batch kernels, and dropped the dead `R=32` branch in `down_split`.
- **Dynamic per-slot QSA KV cache growth (~4.86 GB less wired GPU memory at `-c 32768 -np 8`):** slots now start at 4,096-token KV capacity and grow seamlessly up to `max_ctx` on demand via inline GPU blit copy, eliminating macOS Metal working-set weight-unwiring stalls on 36 GB Macs while keeping full 32k+ context and bit-identical growth parity.
- **1-tile multi-stream speculation & adaptive single-stream drafting:** capped multi-stream verification batches (`>= 3` lanes) to a single 16-row GPU tile with lag-balanced `worth_verifying()` priority (collapsing 8-stream straggler spread), added per-slot EMA adaptive `draft_block` (`8` on prose, `12`/`16` on code/refactor), and coalesced simultaneous multi-stream HTTP bursts into a single `prefill_batch`.
- **Hidden GDN replay, bounded QSA indexer skip & Metal 4 kernel/runtime upgrades:** double-buffered `s.gates` to overlap GDN state replay inside Layer `g` (`0.98 ms → 0.00 ms`), overlapped `d.context` + `rmsnorm` with `HEAD` and `encode_compaction` with `encode_draft`, skipped all 10 QSA sparse indexer projections/dispatches whenever `prompt + limit` stays inside dense QSA (`<= 2048`), parallelized `jet_hc_up_mix_t` epilogue across 4 simdgroups + fused `output_hc`, halved GDN conv decode register pressure with `bfloat4`, hoisted the 4th QSA page-loop barrier, narrowed Metal 4 compute barriers to `MTLStageDispatch` with exact deferred `MTLStages` blit tracking, upgraded `JetPleStore` to 4-way set-associative, and lowered `JET_PLE_ADVISE` (`256 → 32`) to cut cold PLE SSD tail latency.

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

[0.4.1]: https://github.com/michael-berardi/jet/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/michael-berardi/jet/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/michael-berardi/jet/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/michael-berardi/jet/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/michael-berardi/jet/releases/tag/v0.1.0
