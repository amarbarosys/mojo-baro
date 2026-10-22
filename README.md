# mojo-baro

An LLM inference engine for AMD RDNA3 GPUs, with every GPU kernel written in
[Mojo](https://www.modular.com/mojo). It serves chat over an OpenAI-compatible
HTTP API on one RX 7900 XTX.

On matched Q4_0 weights it decodes the dense Qwythos-9B **1.34x faster than
llama.cpp** (148.89 against 111.34 tok/s, 20-prompt median, same job). On the
35B MoE it is level with llama.cpp. On q8, and on packs built from Q4_K_M, it
is still behind. Every number here has a preregistered protocol in `bench/`
and a check you can run.

The project is about the kernels. Consumer RDNA3 cards are where most people
have 24 GB of VRAM, and the vendor libraries are not tuned for them. This repo
measures how much of that gap is real.

**Have an AMD GPU that is not a 7900 XTX?** Your card is the most useful thing
you can contribute. See [docs/amd-family.md](docs/amd-family.md): fifteen
minutes, no model weights needed.

## Results

### Decode against llama.cpp

Same box, same GGUF, greedy, no speculation on either side.

| model, weights | llama.cpp tok/s | mojo-baro tok/s | ratio |
|---|---|---|---|
| **Qwythos-9B, Q4_0 both sides, 20-prompt median, 2026-10-12** | **111.34** | **148.89** | **1.34x** |
| Qwythos-9B, q8 | 74.1 | 68.8 | 0.94x |
| Ornith-1.5-9B, packed from Q4_K_M | 88.8 | 80.8 | 0.91x |
| Qwen2.5-7B Q4_K_M, native K-quant path (3-prompt quick run) | 121.2 | 132.8 | 1.10x |
| RegesCore-35B MoE (different stints) | 109.92 | 111.89 | 1.02x |

The Q4_0 row is one same-stint job ([`bench/llama-stint-protocol.md`](bench/llama-stint-protocol.md)):
ours faster on 20/20 prompts. llama.cpp ran in its fast configuration (flash
attention, f16 KV); ours ran with f32 KV. A ratio is only quoted as a claim when
both sides were measured in the same stint; the other rows are older or shorter
runs and say so.

- **Speculative decode** with the model's own MTP head is on by default and
  gives output identical to plain greedy decode: 1.104x at k=2 as a 20-prompt
  median ([`bench/mtp-protocol.md`](bench/mtp-protocol.md)).
- **Prefill** is within about 1.3x of llama.cpp from 8k to 32k context
  (17.42 s against 13.18 s at 32k), using f16 WMMA flash attention and a
  one-wave SSM scan.
- **Sampling** runs on the device inside the decode loop and composes with
  speculation: T=0.7, top_p 0.9 at 147.15 tok/s.

### A cold-cache vendor beat at the decode shape

Single-token decode streams weights out of VRAM. At **M=1, K=4096, N=12288**,
with weights rotated out of the 96 MB Infinity Cache
([`bench/coldcache-protocol.md`](bench/coldcache-protocol.md)):

| kernel | us per launch |
|---|---|
| `amar_matmul_skinny_v2` CPT=8 | 137.8 to 138.9 |
| **`amar_matmul_skinny_m1` CPT=8** | **121.2 to 121.8** |
| hipBLASLt f16 | 122.1 to 123.3 |

The ranges do not overlap; the margin is about 1%. The cause is occupancy, not
bytes: one row drops the LDS staging and shrinks the accumulator, so more waves
stay resident. It took four preregistered rounds, three of which falsified
their own predictions.

### An fp16 WMMA GEMM ahead of hipBLASLt

Two LDS buffers, one barrier per K-step, a two-deep global prefetch,
XOR-swizzled A, 188 VGPR and no spills; the tile shape is picked per launch
([`bench/wmma-fp16-protocol.md`](bench/wmma-fp16-protocol.md)):

| size | 256 | 512 | 1024 | 1536 | 2048 | 3072 | 3584 |
|---|---|---|---|---|---|---|---|
| **ours, GFLOP/s** | 6372 | 30642 | 74824 | 93632 | 91300 | 99307 | 105786 |
| hipBLASLt | 6288 | 26324 | 63623 | 69332 | 80203 | 97224 | 85671 |
| ratio | 1.01 | 1.16 | 1.18 | 1.35 | 1.14 | 1.02 | 1.24 |

These sizes fit in the Infinity Cache for both sides, so this is a warm-cache
comparison. 4096³ is left out: its buffers total 100.7 MB, over the cache, and
the same binary read anywhere from 91k to 99k GFLOP/s.

## What runs

| model | architecture | engine |
|---|---|---|
| Qwythos-9B, Ornith-1.5-9B | `qwen35` (hybrid SSM + attention, MTP head) | `serve/engine.mojo`: chat server, speculative decode, prefix checkpoints, 32k context |
| RegesCore-35B | `qwen35moe` (256 experts, top 8) | `serve/engine.mojo`; routed experts can live in host RAM (expert tier) |
| Qwen3.8-Flash-Next | `qwen4exp` (512 experts, 74.5 GB, larger than RAM and VRAM) | `serve/q4x.mojo`, weights read in place from the GGUF shards |
| Llama-3.2-1B, Qwen2.5-7B, granite-4.2-3b, lily-7b, Spark-X2.5-4B | `llama`, `qwen2`, `granite`, `spark2_5` | `serve/spark.mojo`, generated from the GGUF's own header |

Identity against llama.cpp is checked by **teacher-forced agreement**: both
engines are fed the same token ids and the top-1 predictions are compared, over
20 prompts. Greedy token equality is not used past about 256 tokens, because
llama.cpp's own f16-KV configuration fails it against its own f32 reference.

The full list of features, each with its status word and the check behind it,
is [`docs/CAPABILITIES.md`](docs/CAPABILITIES.md). Failed and default-off
features are listed there on purpose.

Model weights are not distributed with this repo.

## Building

Requires ROCm 7.2, CMake, Rust (for the server) and
[`uv`](https://docs.astral.sh/uv/). Nothing is installed machine-wide: `uv sync`
creates a repo-local `.venv` pinning `max[all]==26.5.0` (Mojo 1.0.0).

```sh
uv sync              # repo-local .venv with the pinned Mojo/MAX toolchain
bench/preflight.sh   # CPU only: CI checks, every test and both engines build
./run-tests.sh       # needs the card: parity tests and the kernel census
```

Serve any supported GGUF with one command:

```sh
tools/baro serve MODEL.gguf [--port 8080] [--chat-template-file PATH] [--rebuild]
```

It reads the architecture and dimensions from the GGUF header, builds the
engine and weight pack on a cache miss (`~/.cache/baro/`, override with
`$BARO_CACHE`), and reuses them for every checkpoint of the same shape. An
unsupported architecture or tokenizer is refused before any build starts.

## The server

`baro-serve` (Rust, `serve/src/`) keeps one engine process alive and speaks
the OpenAI API: `/v1/chat/completions` and `/v1/completions` with SSE
streaming, `/v1/models`, `/v1/cancel`, `/v1/fork`, `/tokenize`, `/detokenize`,
`/health`, plus an Ollama-compatible API.

- Tool calls come back in the OpenAI `tool_calls` shape. `response_format` with
  a JSON schema is enforced by a device token mask.
- Each message boundary is checkpointed, so a follow-up turn prefills only the
  new message.
- One request decodes at a time.

`tools/baro chat` is a terminal client. The contract between server and engine
is [`serve/PROTOCOL.md`](serve/PROTOCOL.md).

## How numbers get into this repo

Every performance claim is preregistered: the question, the instrument, the
predicted range and the falsifier are committed **before** the run, and the
result is recorded against them whether or not it agreed
([`bench/PROTOCOL-RULES.md`](bench/PROTOCOL-RULES.md)).

An early baseline here recorded a 2x lead over hipBLASLt. It was measuring an
untuned vendor call: fixing three defects in our own shim took hipBLASLt from
2497 to 5201 GFLOP/s and erased the lead. **A vendor baseline that looks easy
to beat is a bug in your harness until proven otherwise.**

`bench/` is a lab notebook, not a product. Its scripts assume the author's
machine (llama.cpp at `$HOME/llama.cpp`, models under `$HOME/Models`, a local
GPU job queue). Read it for the method; expect to edit paths before it runs
elsewhere. Some protocols cite lane reports under `exchange/`; those live in
the private development history this repo was squashed from.

## Layout

| | |
|---|---|
| `kernels/` | Mojo GPU kernels and their parity tests ([`docs/KERNELS.md`](docs/KERNELS.md), generated) |
| `serve/` | the engines, tokenizer, prefix cache and the Rust server |
| `bench/` | benchmark harnesses and the frozen protocols |
| `shim/` | C++ hipBLASLt shim behind a C ABI, the vendor reference |
| `tools/` | GGUF packer, reference implementations, gates |
| `latentos/` | state handoff between engine processes (memfd and HIP IPC) |
| `docs/` | [`BASELINE.md`](docs/BASELINE.md) holds every verified number and known trap |

The tokenizer is Mojo, bit-equal to llama.cpp on the same GGUF
([`docs/TOKENIZER.md`](docs/TOKENIZER.md)).

## Portability

Everything is measured on one card, and RDNA3 specifics matter: wave size 32
(not 64 as on CDNA), 64 KB LDS per block, tile parameters swept for 96 compute
units and a 96 MB Infinity Cache. Other RDNA3 cards use the same ISA, so the
kernels should build, but whether the tuning holds is unmeasured.
[docs/amd-family.md](docs/amd-family.md) asks for exactly that.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) lists where help is wanted, the check that
decides each item, and the template every change fills in.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party material
is named in the NOTICE: the vendored `toml/` reader (DataBooth, Apache-2.0) and
the pre-tokenizer regexes in `serve/pretok-table.json` (from llama.cpp, MIT).
llama.cpp is fetched at a pinned commit, never redistributed.
