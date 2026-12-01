# mojo-baro

An LLM inference engine for AMD RDNA3 GPUs. Every GPU kernel is written in
[Mojo](https://www.modular.com/mojo). One RX 7900 XTX serves chat over OpenAI-,
Anthropic- and Ollama-compatible HTTP APIs, from a GGUF file, with no Python at run time.

| at a glance (7900 XTX, 20-prompt medians unless noted) | |
|---|---|
| Qwythos-9B Q4_0, plain decode | **148.89 tok/s, 1.34x llama.cpp** (111.34, same job) |
| Qwythos-9B q4, MTP k=2 with turbo window GEMVs (default) | **168.88 tok/s**, ids identical to the base build 20/20 |
| Qwythos-9B Q8_0 | 80.38 tok/s, 1.07x llama.cpp |
| Ornith-1.5-9B Q4_K_M, native K-quant pack | 99.53 tok/s, 1.06x llama.cpp; prefill 0.80x of llama.cpp's time at 16k |
| Qwen3.8-27B q4, DFlash2 on the 4-bit WMMA verify window (nerkyor profile) | **88.42 tok/s**, MTP k=2 86.28 in the same job |
| RegesCore-35B MoE | 111.89 tok/s, level with llama.cpp |
| Qwen3.8-Flash-Next, 74.5 GB, 512 experts from host RAM | 50 to 59 tok/s |
| Llama-3.2-1B (generic engine) | 562.8 tok/s, 1.36x llama.cpp |

Every number has a preregistered protocol in `bench/` and a check you can run. The
toolchain moved to Mojo 1.2.0 on 2026-10-29; rows dated before that are older-toolchain
numbers (see [Results](#results)).

The project is about the kernels. Consumer RDNA3 cards are where most people have
24 GB of VRAM, and the vendor libraries are not tuned for them. This repo measures how
much of that gap is real.

**Have an AMD GPU that is not a 7900 XTX?** Your card is the most useful thing you can
contribute. See [docs/amd-family.md](docs/amd-family.md): fifteen minutes, no model
weights needed.

## Quick start

You need Linux with ROCm 7.2 or newer, an RDNA3 card (tuned on the RX 7900 XTX, gfx1100),
[`uv`](https://docs.astral.sh/uv/), `jq`, `curl`, and a GGUF file of a
[supported architecture](GUIDE.md#what-runs). No weights ship with this repo.

```sh
git clone https://github.com/amarbarosys/mojo-baro && cd mojo-baro
uv sync                    # repo-local .venv with the pinned Mojo/MAX toolchain, nothing machine-wide
tools/baro doctor          # checks GPU, ROCm, /dev/kfd, toolchain, disk; every FAIL prints its fix
tools/baro serve ~/Models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

`serve` takes a plain GGUF as downloaded. The first run for a model shape compiles an engine
and converts the weights (`[1/3]`, `[2/3]`, one to five minutes); both are cached in
`~/.cache/baro/`, so every later start takes seconds. `tools/baro` with no arguments lists
every command and the GGUF files in `~/Models`.

| want | command |
|---|---|
| a model by Hugging Face repo and file | `tools/baro pull REPO FILE --yes` |
| a server that stays up (systemd user unit) | `tools/baro enable MODEL.gguf`, `tools/baro disable` |
| a long context or a small VRAM budget | `--mode long`, `--mode low-vram` |
| a terminal chat, a desktop window | `tools/baro chat`, `tools/baro gui --model MODEL.gguf` |
| no toolchain on the host | `docker build -t mojo-baro -f Containerfile .` (run line in the file) |

Rust is needed only if `serve/target/release/baro-serve` is missing (`serve` builds it with
cargo). The long form, with results, the API, configuration and troubleshooting, is
[GUIDE.md](GUIDE.md).

### Talk to it

```sh
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "Name the capital of France in one word."}],
  "max_tokens": 16000
}' | jq -r '.choices[0].message.content'
```

Streaming uses server-sent events, the same as the OpenAI API:

```sh
curl -sN localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a haiku about GPUs."}],"stream":true}'
```

Any OpenAI client works with `base_url="http://localhost:8080/v1"` and any API key.
Anthropic SDK clients and Claude Code work against `/v1/messages` on the same port.
Ollama clients work against `/api/*`. The browser page is at `http://localhost:8080/`.

## More

[How it works](GUIDE.md#how-it-works) · [Results](GUIDE.md#results) · [What runs](GUIDE.md#what-runs) ·
[The server and its API](GUIDE.md#the-server-and-its-api) · [Clients](GUIDE.md#clients-terminal-window-browser) ·
[Configuration](GUIDE.md#configuration) · [Other backends](GUIDE.md#other-backends-cpu-nvidia-rdna4-phone) ·
[Testing](GUIDE.md#testing) · [Measuring](GUIDE.md#measuring) · [Troubleshooting](GUIDE.md#troubleshooting) ·
[How numbers get into this repo](GUIDE.md#how-numbers-get-into-this-repo) · [Layout](GUIDE.md#layout) ·
[Contributing](GUIDE.md#contributing) · [License](GUIDE.md#license)

