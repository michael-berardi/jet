# Benchmarks

Measured on Apple M5 Max (32-core GPU, 36 GB unified memory, macOS 27.0.1) with `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (14.5 GB) and `DFlash2-Q8_0` (411 MB), greedy decoding unless noted, reasoning off.

## Jet 0.2.0 vs. stock prior release (A/B, December 2026)

Back-to-back runs on the same Apple M5 Max with identical prompts, model files, and flags (`-c 8192 -np 2 --ple-cache-mb 64` for the HTTP suite; `-np 1` for long-context CLI runs). Tokens per pass is deterministic for greedy runs and independent of host load.

| Workload | Jet 0.2.0 | Prior release | Delta | Greedy parity |
|---|---:|---:|---:|---|
| Prose, greedy (`T=0`) | **185.9 tok/s** (`2.99` tok/pass) | 123.5 tok/s (`2.96` tok/pass) | +50.5% tok/s | Bit-identical |
| Code refactor, Rust (HTTP) | **643.4 tok/s** (`5.24` tok/pass) | 625.6 tok/s (`5.15` tok/pass) | +2.8% tok/s | Bit-identical |
| Code refactor, Rust (`jet run`) | **472.9 tok/s** (`12.95` tok/pass) | (`10.62` tok/pass) | **+21.9% tok/pass** | Bit-identical |
| `repeat_penalty=1.1`, `T=0` | **174.4 tok/s** (`3.80` tok/pass) | 75.9 tok/s (`1.97` tok/pass) | **2.3× tok/s** (+92.9% tok/pass) | Bit-identical to CPU |
| `min_p=0.05` (`T=0.6`, `top_k=40`) | **165.3 tok/s** (`4.28` tok/pass) | 93.5 tok/s (`2.55` tok/pass) | **1.77× tok/s** (+67.8% tok/pass) | GPU top-k/top-p/min-p |
| Pure `top_p=0.95` (`top_k=0`, `T=0.7`) | **176.8 tok/s** (`3.62` tok/pass) | 85.7 tok/s (`1.70` tok/pass) | **2.06× tok/s** (+112.9% tok/pass) | Exact shard Z |
| Multi-turn restore after 2,100-tok reply | **175.0 tok/s** (`3.15` tok/pass) | 148.6 tok/s (`2.35` tok/pass) | **+34.0% tok/pass** | Bit-identical |
| 2 streams concurrent, greedy | **277.7 tok/s** (`3.09` tok/pass) | 256.4 tok/s (`2.37` tok/pass) | **+30.4% tok/pass** | Bit-identical |
| Dense prefill at `-c 131072` (1,398 tok) | **4,680 tok/s** (299 ms) | 3,878 tok/s (361 ms) | **+20.7% prefill** | Bit-identical |
| Dense prefill at `-c 262144` (1,398 tok) | **4,466 tok/s** (313 ms) | 4,024 tok/s (347 ms) | **+11.0% prefill** | Verified |

## Memory and size (Jet 0.2.0)

| Measure | Jet 0.2.0 | Prior release | Delta |
|---|---:|---:|---:|
| QSA `index_history` per slot (`-c 32768`) | **97 KB** (ping-pong tail) | 84 MB | **−83.9 MB/slot** (~591 MB net saved at `-np 8`) |
| QSA `index_history` per slot (`-c 131072`) | **97 KB** (ping-pong tail) | 336 MB | **−335.9 MB/slot** (~2.61 GB net saved at `-np 8`) |
| `jet run` slots allocated | **1** | 8 | **~3.4 GB saved** at `-c 32768`, **~10.5 GB** at `-c 131072` |
| Installed size (`jet` + `jet.metallib`) | **8.1 MB** (1,014,040 + 7,112,223 B) | 8.1 MB | Unchanged |

## Quality and parity checks (Jet 0.2.0)

| Check | Result |
|---|---|
| Greedy output, drafting on vs. off: prose, Rust refactor, 5,033-token sparse QSA needle | Bit-identical across all cases |
| Greedy output, Jet 0.2.0 vs. prior release: prose, Rust refactor, `repeat_penalty=1.1`, 2,100-token turn, restored multi-turn, 5,033-token sparse QSA | Bit-identical across all cases |
| Unit test suite (`make test`) | 43 passed, 0 failed |

Cross-engine 3-round comparisons against stock Splash and stock llama.cpp require an idle M5 Max host and will be refreshed in the next idle benchmark window.

## Run it yourself

Use your own copies of the models. Run one server at a time and let the machine cool between rounds.

```sh
# Jet
jet serve -m /path/to/model.gguf --draft-model /path/to/draft.gguf \
  -c 32768 -np 8 --port 8080

# llama.cpp
llama-server -m /path/to/model.gguf -c 32768 -np 8 --port 8080

# Splash 1.9.0
splash serve --model ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS --model-dir <gguf> --offline --language-only --no-webui --max-context 32768 --max-concurrent-requests 8 --max-cache-disk 0
```

Send the same request to each, with a new prompt every time so that no engine reuses cached state:

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "YOUR PROMPT"}],
    "temperature": 0,
    "max_tokens": 512,
    "stream": true,
    "stream_options": {"include_usage": true},
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

To check greedy parity, run the same prompt twice and compare:

```sh
jet run -m /path/to/model.gguf --draft-model /path/to/draft.gguf -p "YOUR PROMPT" > on.txt
jet run -m /path/to/model.gguf --no-draft -p "YOUR PROMPT" > off.txt
cmp on.txt off.txt && echo identical
```
