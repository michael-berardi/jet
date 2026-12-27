# Architecture

Jet is one process: a Clack host, a thin Objective-C layer over Metal 4, and a library of precompiled kernels.

| Part | Files | Job |
|---|---|---|
| Command line | `src/main.cl`, `src/config.cl` | `serve`, `run`, `inspect` and their options |
| HTTP server | `src/server.cl` | OpenAI and Anthropic APIs, SSE streaming |
| Chat format | `src/chat.cl`, `src/tokenizer.cl` | ChatML, tool calls, reasoning, tokenization |
| Scheduler | `src/scheduler.cl` | Slots, batching, cancellation, idle release |
| Engine | `src/model_qwen4.cl` | Model passes, state, drafting, verification |
| Lookup | `src/lookup.cl` | 3-gram suffix index |
| Sampling | `src/sampler.cl` | Temperature, top-k, top-p, min-p, penalties, stops |
| Vision | `src/vision.cl` | Image decoding and the vision tower |
| Model files | `src/gguf.cl` | GGUF metadata and tensors |
| Metal layer | `src/ffi.cl`, `platform/macos/` | Devices, buffers, pipelines, command submission |
| Kernels | `kernels/` | All GPU work, compiled into `jet.metallib` |

## A request

1. A connection thread parses the request, renders the chat template and sends a job to the engine over a channel.
2. One thread owns the engine. It gives the job a free slot, choosing the one that already holds the longest usable part of the prompt.
3. Prompts are read in passes of up to 1,024 tokens, or 512 while other answers are being written. Decode steps run between those passes, so active streams keep moving.
4. Each decode step advances all active slots in shared GPU passes. Text goes back through a channel and out as SSE events.
5. When a client disconnects, its job is cancelled and its slot is freed.

## The model

Jet implements Qwen4-35B-A3B (`qwen4exp` in GGUF) and no other architecture.

| Component | Detail |
|---|---|
| Layers | 40: every fourth uses sparse attention (QSA), the other 30 use Gated DeltaNet |
| Hidden size | 2,048, in four Hyper-Connection streams |
| Feed-forward | Mixture of experts: 256 experts, 8 active per token, plus a shared expert |
| N-gram layer | Rows of a large embedding table, read from the model file as needed and cached in memory |

Matrix weights can be `f32`, `f16`, `bf16`, `q8_0`, `q6_k`, `q5_k`, `q4_k`, `q4_0`, `iq4_nl`, `iq4_xs`, `iq3_s`, `iq3_xxs`, `iq2_s`, `iq2_xs`, `iq2_xxs` or `iq1_m`. Not every format works for every tensor. An unsupported tensor stops loading with an error that names it.

At load, Jet measures the memory it needs, allocates it once, and repacks quantized matrices on the GPU into an interleaved 32-row layout that takes the same number of bytes. File reading and repacking overlap.

## Speculative decoding

Drafting is on when a DFlash2 model is given with `--draft-model`, or when a file with `-DFlash2` in its name is next to the target model.

1. **Draft.** DFlash2 reads hidden states from five layers of the target model and proposes a tree of likely continuations.
2. **Look up.** An index of the sequence's 3-grams finds earlier places with the same recent tokens. What followed there, up to 8 tokens, joins the tree. This is why refactoring, which repeats much of its input, gains most.
3. **Choose.** Jet verifies a proposal only if its probability justifies the added GPU time. The limit is 16 rows per sequence and 64 per pass.
4. **Verify.** The target model runs over the tree in one pass and keeps the path it agrees with.

Verification rows use kernels whose results do not depend on how many rows run together. That is how greedy output stays the same with drafting on or off. `--no-draft` turns drafting off.

Recurrent state cannot be shortened like a KV cache. A pass therefore leaves the state it read untouched, and the next pass advances it over the accepted tokens only.

## Memory

| Data | Default | Option |
|---|---|---|
| Context per slot | 32,768 tokens | `--ctx-size` |
| Slots | 8 | `--parallel` |
| KV cache | `int8` | `--kv-format bf16`, `int8` or `nvfp4` |
| Recurrent state | `bf16` | `--state-format bf16` or `fp32` |
| N-gram row cache | 512 MiB | `--ple-cache-mb` |
| Release the model when idle | Off | `--idle-release-sec` |

Every slot has the full context length. State at the end of a prompt is kept, so the next turn of a chat continues from there.

## HTTP API

| Endpoint | Shape |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat |
| `POST /v1/completions` | OpenAI text completion |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/messages/count_tokens` | Anthropic token counting |
| `POST /tokenize` | Raw prompt token counting |
| `GET /v1/models` | Served model names |
| `GET /health` | 200 when the model is loaded, 503 before |

Images must be base64 `data:image/...` URLs in OpenAI requests; Jet never downloads them. An invalid image gets HTTP 400.

Current limits:

- One answer per request (`n` must be 1).
- `response_format` is not enforced. Ask for JSON in the prompt and validate the answer.
- No authentication or TLS. See [SECURITY.md](../SECURITY.md).

## Requirements

Jet needs Metal 4 and the GPU neural accelerators introduced with M5, on macOS 26.4 or newer. It checks for both at startup and stops with an error if either is missing.
