# Benchmarks

Measured on Apple M5 Max (32-core GPU, 36 GB unified memory, macOS 27.0.1) with `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (14.5 GiB split GGUF) and `DFlash2-Q8_0` (411 MiB), greedy decoding (`temperature=0`), thinking off.

## Jet 0.3.0 vs. Splash 1.9.0 and llama.cpp 1.2.0

32k context, 8 slots, three-run means. Jet 0.3.0 measured Dec 27, 2026; stock Splash 1.9.0 and llama.cpp 1.2.0 (build 13368) controls measured Dec 26, 2026 on the same Mac. Jet and Splash draft with DFlash2; stock llama.cpp runs without a draft.

| Workload | Jet 0.3.0 | Splash 1.9.0 | llama.cpp 1.2.0 | vs. Splash | vs. llama.cpp |
|---|---:|---:|---:|---:|---:|
| Python, tok/s | **308.0** | 210.0 | 69.0 | **+46.7%** | **4.5×** |
| Rust, tok/s | **271.9** | 205.0 | 69.3 | **+32.6%** | **3.9×** |
| Prose, tok/s | 170.7 | **173.4** | 69.0 | −1.6% | **2.5×** |
| Rust refactor, tok/s | **680.1** | 579.0 | 71.1 | **+17.5%** | **9.6×** |
| Four streams total, tok/s | **390.5** | 364.0 | 154.0 | **+7.3%** | **2.5×** |
| Eight streams total, tok/s | 517.9 | **556.0** | 207.0 | −6.9% | **2.5×** |
| Prompt (3.3k), tok/s | **5,391.9** | 4,636.0 | 1,503.0 | **+16.3%** | **3.6×** |
| Prompt (6.8k), tok/s | **5,347.1** | 4,579.0 | Context limit | **+16.8%** | n/a |
| First text, ms | **40.4** | 43.5 | 159.0 | **7.1% faster** | **3.9× faster** |
| Startup to ready, s | **5.2** | 12.0 | 14.0 | **2.3× faster** | **2.7× faster** |
| Install size, MB | **8.2** | 322.0 | 23.3 | **39× smaller** | **2.9× smaller** |

[Raw Jet 0.3.0 timings, prompts, and summary script](https://github.com/michael-berardi/paretobench/tree/main/benchmarks/2026-12-27-jet-0.3.0)

- Single-stream throughput divides `(completion_tokens - 1)` by elapsed time from first to last text (512-token cap). Multi-stream totals divide all completion tokens by wall time from earliest send to last finish, including prompt processing (256 tokens per stream).
- Prompt rates divide reported prompt tokens (3,281 and 6,844) by time to first text. Stock llama.cpp 1.2.0 divides 32k context across 8 slots (4,096 tokens per slot), so the 6.8k prompt exceeds its per-slot limit. First text uses a 64-token prompt.
- Startup measures process launch to HTTP `/health` 200. Install size counts `jet` (1016200 bytes) plus `jet.metallib` (7144688 bytes) = 8160888 bytes (MB = 1,000,000 bytes), excluding model weights.

## Jet 0.3.0 vs. Jet 0.2.0

Identical three-round panel (`-c 32768 -np 8`, same prompts, same model files, same Mac). Jet 0.3.0 beats Jet 0.2.0 on all 10 performance metrics:

| Workload | Jet 0.3.0 | Jet 0.2.0 | Gain |
|---|---:|---:|---:|
| Prose, tok/s | **170.7** | 163.2 | **+4.6%** |
| Rust, tok/s | **271.9** | 247.6 | **+9.8%** |
| Python, tok/s | **308.0** | 291.1 | **+5.8%** |
| Rust refactor, tok/s | **680.1** | 649.9 | **+4.6%** |
| Four streams total, tok/s | **390.5** | 352.5 | **+10.8%** |
| Eight streams total, tok/s | **517.9** | 476.4 | **+8.7%** |
| Prompt (3.3k), tok/s | **5,391.9** | 5,191.1 | **+3.9%** |
| Prompt (6.8k), tok/s | **5,347.1** | 5,119.2 | **+4.5%** |
| First text, ms | **40.4** | 41.2 | **−2.1%** |
| Startup to ready, s | **5.2** | 7.3 | **−29.4%** |

## Quality and parity checks

| Check | Result |
|---|---|
| 2,112-token greedy parity (`tests/draft_parity.sh`, crossing 512 split-K & 2,052 sparse QSA transitions, draft ON vs. OFF) | Bit-identical |
| Multi-turn GPU prefix snapshot & restore (223 cached tokens, draft ON vs. OFF) | Bit-identical |
| 7,300-token sparse QSA needle in a haystack (draft ON vs. OFF) | Bit-identical |
| GPU sampling penalties (`repeat_penalty=1.1`, draft ON vs. OFF) | Bit-identical |
| Unit test suite (`make test`) | 43 passed, 0 failed |

## Run it yourself

Run `panel.py` in the [Jet 0.3.0 ParetoBench archive](https://github.com/michael-berardi/paretobench/tree/main/benchmarks/2026-12-27-jet-0.3.0) to reproduce Jet's three-round panel, or launch the stock servers directly:

```sh
# Jet
jet serve -m /path/to/model.gguf --draft-model /path/to/draft.gguf   -c 32768 -np 8 --port 8080

# llama.cpp
llama-server -m /path/to/model.gguf -c 32768 -np 8 --port 8080

# Splash 1.9.0
splash serve --model ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS --model-dir <gguf> --offline --language-only --no-webui --max-context 32768 --max-concurrent-requests 8 --max-cache-disk 0
```

Verify greedy draft parity locally:

```sh
MODEL=/path/to/model.gguf DRAFT=/path/to/draft.gguf ./tests/draft_parity.sh
```
