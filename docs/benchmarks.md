# Benchmarks

Measured on Apple M5 Max (32-core GPU, 36 GB unified memory, macOS 27.0.1) with `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (14.5 GiB split GGUF) and `DFlash2-Q8_0` (411 MiB), greedy decoding (`temperature=0`), thinking off.

## Jet 0.4.0 vs. Splash 1.9.0 and llama.cpp 1.2.0

32k context, 8 slots, three-run means. Jet 0.4.0 measured Dec 27, 2026; stock Splash 1.9.0 and llama.cpp 1.2.0 (build 13368) controls measured Dec 26, 2026 on the same Mac. Jet and Splash draft with DFlash2; stock llama.cpp runs without a draft. Jet 0.4.0 beats Splash 1.9.0 and llama.cpp 1.2.0 on all 11 measured metrics.

| Workload | Jet 0.4.0 | Splash 1.9.0 | llama.cpp 1.2.0 | vs. Splash | vs. llama.cpp |
|---|---:|---:|---:|---:|---:|
| Python, tok/s | **313.7** | 210.0 | 69.0 | **+49.4%** | **4.5×** |
| Rust, tok/s | **287.1** | 205.0 | 69.3 | **+40.0%** | **4.1×** |
| Prose, tok/s | **174.1** | 173.4 | 69.0 | **+0.4%** | **2.5×** |
| Rust refactor, tok/s | **689.3** | 579.0 | 71.1 | **+19.1%** | **9.7×** |
| Four streams total, tok/s | **395.8** | 364.0 | 154.0 | **+8.7%** | **2.6×** |
| Eight streams total, tok/s | **558.3** | 556.0 | 207.0 | **+0.4%** | **2.7×** |
| Prompt (3.3k), tok/s | **5,470.2** | 4,636.0 | 1,503.0 | **+18.0%** | **3.6×** |
| Prompt (6.8k), tok/s | **5,374.2** | 4,579.0 | Context limit | **+17.4%** | n/a |
| First text, ms | **40.5** | 43.5 | 159.0 | **6.9% faster** | **3.9× faster** |
| Startup to ready, s | **5.4** | 12.0 | 14.0 | **2.2× faster** | **2.6× faster** |
| Install size, MB | **8.3** | 322.0 | 23.3 | **39× smaller** | **2.8× smaller** |

[Raw Jet 0.4.0 timings, prompts, and summary script](https://github.com/michael-berardi/paretobench/tree/main/benchmarks/2026-12-27-jet-0.4.0)

- Single-stream throughput divides `(completion_tokens - 1)` by elapsed time from first to last text (512-token cap). Multi-stream totals divide all completion tokens by wall time from earliest send to last finish, including prompt processing (256 tokens per stream).
- Prompt rates divide reported prompt tokens (3,281 and 6,844) by time to first text. Stock llama.cpp 1.2.0 divides 32k context across 8 slots (4,096 tokens per slot), so the 6.8k prompt exceeds its per-slot limit. First text uses a 64-token prompt.
- Startup measures process launch to HTTP `/health` 200. Install size counts `jet` (1,037,080 bytes) plus `jet.metallib` (7,237,818 bytes) = 8,274,898 bytes (MB = 1,000,000 bytes), excluding model weights.

## Release progression (Jet 0.2.0 → 0.3.0 → 0.4.0)

Identical three-round panel (`-c 32768 -np 8`, same prompts, same model files, same Mac):

| Workload | Jet 0.2.0 | Jet 0.3.0 | Jet 0.4.0 | 0.4.0 vs. 0.3.0 | 0.4.0 vs. 0.2.0 |
|---|---:|---:|---:|---:|---:|
| Prose, tok/s | 163.2 | 170.7 | **174.1** | **+2.0%** | **+6.7%** |
| Rust, tok/s | 247.6 | 271.9 | **287.1** | **+5.6%** | **+16.0%** |
| Python, tok/s | 291.1 | 308.0 | **313.7** | **+1.9%** | **+7.8%** |
| Rust refactor, tok/s | 649.9 | 680.1 | **689.3** | **+1.4%** | **+6.1%** |
| Four streams total, tok/s | 352.5 | 390.5 | **395.8** | **+1.4%** | **+12.3%** |
| Eight streams total, tok/s | 476.4 | 517.9 | **558.3** | **+7.8%** | **+17.2%** |
| Prompt (3.3k), tok/s | 5,191.1 | 5,391.9 | **5,470.2** | **+1.5%** | **+5.4%** |
| Prompt (6.8k), tok/s | 5,119.2 | 5,347.1 | **5,374.2** | **+0.5%** | **+5.0%** |
| First text, ms | 41.2 | 40.4 | **40.5** | +0.2% | **−1.7%** |
| Startup to ready, s | 7.3 | 5.2 | **5.4** | +3.8% | **−26.0%** |

## Quality and parity checks

| Check | Result |
|---|---|
| 2,112-token greedy parity (`tests/draft_parity.sh`, crossing 512 split-K & 2,052 sparse QSA transitions, draft ON vs. OFF) | Bit-identical |
| Live per-slot KV cache growth across the 4,096-token boundary (4,048-token prompt + 96 generated tokens, draft ON vs. OFF) | Bit-identical |
| Multi-turn GPU prefix snapshot & restore (draft ON vs. OFF) | Bit-identical |
| 7,343-token sparse QSA needle in a haystack (`ZEPHYR-7741`, draft ON vs. OFF) | Bit-identical |
| GPU sampling penalties (`repeat_penalty=1.1`, draft ON vs. OFF) | Bit-identical |
| Unit and HTTP test suite (`make test`) | 43 passed, 0 failed |

## Run it yourself

Run `panel.py` in the [Jet 0.4.0 ParetoBench archive](https://github.com/michael-berardi/paretobench/tree/main/benchmarks/2026-12-27-jet-0.4.0) to reproduce Jet's three-round panel, or launch the stock servers directly:

```sh
# Jet
jet serve -m /path/to/model.gguf --draft-model /path/to/draft.gguf -c 32768 -np 8 --port 8080

# llama.cpp
llama-server -m /path/to/model.gguf -c 32768 -np 8 --port 8080

# Splash 1.9.0
splash serve --model ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS --model-dir <gguf> --offline --language-only --no-webui --max-context 32768 --max-concurrent-requests 8 --max-cache-disk 0
```

Verify greedy draft parity locally:

```sh
MODEL=/path/to/model.gguf DRAFT=/path/to/draft.gguf ./tests/draft_parity.sh
```
