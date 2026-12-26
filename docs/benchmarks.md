# Benchmarks

Jet 0.1.0 against stock Splash 1.9.0 and stock llama.cpp 1.2.0 on the same Mac, measured in December 2026.

## Conditions

| | |
|---|---|
| Machine | Apple M5 Max, 32-core GPU, 36 GB unified memory |
| System | macOS 27.0.1 |
| Target model | Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, 14.5 GB |
| Draft model | DFlash2-Q8_0, 411 MB |
| Context and slots | `-c 32768 -np 8` |
| Generation | Temperature 0, reasoning off |
| Rounds | 3, alternating between engines, with fresh prompts |
| Figures | Arithmetic mean of the 3 rounds, unless marked as a peak |
| llama.cpp build | 13368 |

Stock means the upstream release with its default configuration, apart from the model, context, slots and port. Splash also ran offline, without its vision part, chat page and disk cache; its [exact command](#run-it-yourself) is below.

**Drafting:** Jet and Splash use DFlash2. Stock llama.cpp 1.2.0 does not support it and runs without a draft, so its decode results compare complete engines, not kernels alone. Prefill does not depend on drafting.

**Context:** llama.cpp divides its context among slots: 32,768 / 8 = 4,096 tokens each. The 6,845-token prompt does not fit, so it has no result there.

## Decode, one stream

| Workload | Jet | Splash | llama.cpp | vs Splash | vs llama.cpp |
|---|---:|---:|---:|---:|---:|
| Prose | **186 tok/s** (peak 207) | 173.4 tok/s | 69.0 tok/s | +7.3% | 2.7× |
| Rust | **212 tok/s** | 205 tok/s | 69.3 tok/s | +3.3% | 3.1× |
| Python | **239 tok/s** | 210 tok/s | 69.0 tok/s | +13.6% | 3.5× |
| Code refactor | **611 tok/s** (peak 622) | 579 tok/s | 71.1 tok/s | +5.6% | 8.6× |

The refactor repeats much of its input, which suits n-gram lookup. Expect prose speeds for new text.

## Decode, concurrent streams

Total tokens per second across all streams:

| Streams | Jet | Splash | llama.cpp | vs Splash | vs llama.cpp |
|---|---:|---:|---:|---:|---:|
| 4 | **446 tok/s** (peak 460) | 364 tok/s | 154 tok/s | +22.5% | 2.9× |
| 8 | **660 tok/s** (peak 696) | 556 tok/s | 207 tok/s | +18.7% | 3.2× |

## Prompt processing

| Workload | Jet | Splash | llama.cpp | vs Splash | vs llama.cpp |
|---|---:|---:|---:|---:|---:|
| First token, about 60 tokens | **38.5 ms** | 43.5 ms | 159 ms | 11.5% less | 4.1× faster |
| Prefill, 3,283 tokens | **5,281 tok/s** (peak 5,387) | 4,636 tok/s | 1,503 tok/s | +13.9% | 3.5× |
| Prefill, 6,845 tokens | **5,147 tok/s** | 4,579 tok/s | Does not fit | +12.4% | n/a |

## Startup and size

| Measure | Jet | Splash | llama.cpp | vs Splash | vs llama.cpp |
|---|---:|---:|---:|---:|---:|
| Cold start | **6 s** | 12 s | 14 s | 2.0× faster | 2.3× faster |
| Installed size | **8.1 MB** | 322 MB | 23.3 MB | 40× smaller | 2.9× smaller |

Jet is two files: the program, 975,320 bytes (`ls -lh`: 952K), and the Metal library, 7,085,883 bytes (6.8M). The table counts 1 MB as 1,000,000 bytes. Models are not included for any engine.

Percentages and ratios can differ by up to 0.2 points from those of the rounded values shown.

## Quality checks

| Check | Result |
|---|---|
| Greedy output with drafting on and off: prose, code, 4k context, 8k needle in a haystack, strict JSON | 5 of 5 bit-identical |
| Vision projector, end to end | Passed; 91 ms on the test PNG |
| Invalid image input | HTTP 400 |

The first check shows that drafting does not change Jet's output. It is not a comparison of answer quality between engines.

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

`<gguf>` is the path to the model. Splash finds its DFlash2 draft by itself and listens on port 8000.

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

Time to first token is the time until the first text arrives. Decode speed is the completion tokens after the first, divided by the time from the first to the last. Count tokens from the reported usage, not from events: with drafting, one event can carry several tokens.

To check greedy parity, run the same prompt twice and compare:

```sh
jet run -m /path/to/model.gguf --draft-model /path/to/draft.gguf -p "YOUR PROMPT" > on.txt
jet run -m /path/to/model.gguf --no-draft -p "YOUR PROMPT" > off.txt
cmp on.txt off.txt && echo identical
```
