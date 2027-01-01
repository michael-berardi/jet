# Contributing to Jet

## Build

You need:

- an M5 or later Mac with macOS 26.4 or newer
- Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`)
- [Clack](https://github.com/michael-berardi/clack) 0.10.13 or newer

```sh
git clone https://github.com/michael-berardi/jet.git
cd jet
make all && make test
```

This creates `build/jet` and `build/jet.metallib`. Keep the two together: Jet looks for the library next to the program. The unit tests need no model.

Try your build with a model you have:

```sh
build/jet run -m /path/to/model.gguf -p "Hello"
```

`JET_PROFILE=1` before that command also prints where the GPU time went.

## Conventions

- Host code is Clack in `src/`. Kernels are Metal 4 in `kernels/`. Objective-C stays in `platform/macos/`, behind the bindings in `src/ffi.cl`.
- Structures shared by the CPU and GPU belong in `kernels/jet_abi.h`. Change both sides together.
- Start Clack files with the `SPDX-License-Identifier: Apache-2.0` line.
- Comments say what the code cannot: layouts, units, limits, and why.
- Errors name their cause and reach the caller. No silent fallbacks.
- No new runtime dependencies, telemetry, built-in model names to download, or personal paths.
- Credit code or tables from other projects in `THIRD_PARTY_NOTICES`, with their license.

## Pull requests

- One change per pull request, with the reason for it.
- `make all && make test` passes. Add a test for each fixed bug or new behavior.
- Drafting must never change greedy output. For changes to kernels, drafting or the scheduler, compare a run with and without `--no-draft` and say which model you used.
- For performance changes, give before and after numbers from the same machine, model and prompts. See [docs/benchmarks.md](docs/benchmarks.md).
- Before publishing a release with a material performance change, rerun Jet using the published protocol and reuse pinned stock results. Only rerun a baseline when its selected version or test conditions change, or the measurement is invalid. Label the version and date of any saved baseline. If prompts or timing definitions differ, report reference values rather than a matched speedup. Publish the prompts, raw timings and conditions, then update the README, benchmark notes, changelog, release notes and public benchmark pages together. Keep same-machine version gains separate from cross-engine comparisons.
- Update the docs and `CHANGELOG.md` when users will notice the change.

Contributions are accepted under the [Apache License 2.0](LICENSE). Report security problems as described in [SECURITY.md](SECURITY.md).
