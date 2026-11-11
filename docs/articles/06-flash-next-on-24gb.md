# A 66 GB mixture-of-experts model decodes on one 24 GB card at 17 ms/token, and at 16K context the limit was one attention kernel

Qwen3.8-Flash-Next has 48 layers, 512 experts per layer and 10 routed per
token. In its 2-bit Q2_0 pack (GSQ-RCO) the file is 66.4 GB. I run it from our
Mojo engine (`serve/q4x.mojo`, Mojo 1.1.0) on one RX 7900 XTX with 24 GB of
VRAM and 64 GB of RAM. Decode went from **119 ms/token to 17** in five
measured rounds, each with a receipt. (17 is the per-token profile line those
rounds used, and the last gate job read 18; the generation-only timer the later
lanes use reads about 20 on the same engine family. The section on the rounds
says which is which.) At a 16K context decode ran at 77.3 ms/token, and under
the profiler one attention kernel took 54.7 ms of every token, not the experts.
A rewrite of that kernel that keeps every float addition in the old order
brought it to **27.4 ms/token**, with the same token ids out and byte-equal
kernel outputs.

## The model does not fit, so the PCIe bus is the memory

The file is two shards. Shard 1 holds the experts (34.0 GB of Q2_0) and 3.6 GB
of everything else; the dense trunk that every token reads lives in VRAM for
good. Shard 2 is one 28.8 GB per-layer token-embedding table, a lookup the engine
reads 16 rows at a time. What is left is the experts: 10 of 512 per layer,
about 0.66 GB per token, 2% of the set. They cannot all sit in VRAM next to the trunk and
the KV cache, so a token may need an expert that is not on the card. This is
what the box moves (Ryzen 7 7800X3D, 64 GB DDR5, a 2 TB NVMe; three runs per
row, medians):

| path | piece | GB/s |
|---|---|---|
| CPU read of RAM, 16 threads | 2.3 GB | 54.0 |
| host pinned memory to VRAM | 1 MB | 15.5 |
| host pinned memory to VRAM | 64 MB | 28.5 |
| host pageable memory to VRAM | 1 MB | 0.6 |
| NVMe random read, queue depth 1 to 16 | 0.86 to 1.35 MB | 1.4 to 2.4 |

An expert slot in this pack is 1.38 MB. At that size the NVMe delivers 9 to 16%
of the pinned bus, with worst single reads of 50 to 660 ms, and pageable
memory is worse than the disk. Only pinned memory reaches the card at a useful
rate. The engine therefore registers the expert region of the shard file
(35,129 MiB) as pinned host memory in place, so the page-cache pages of the
mmap are what the DMA engine reads, and a miss is three copies straight from
them with no staging memcpy. RAM holds the experts, the card holds a cache of
them, and the bus between the two is the memory system.

## 119 to 17 ms/token in five rounds, each with its own receipt

Each row is one round, measured by its own lane: same job, A then B per
prompt, 20 prompts of 32 teacher-forced tokens, one process per prompt, median
and range over prompts. Receipts are under `exchange/receipts/q4x-strata/`.

| round | what changed | ms/token | receipt |
|---|---|---|---|
| r1 | residual stream and the small ops (norms, hyper-connection mixes, SSM and attention glue) moved from host code to GPU kernels; syncs per token about 530 to 49 | 119 (105..142) to 37.5 (32..41) | `r1-ab20-A-vs-B.txt` |
| r3a | misses DMA from the registered mmap; cache sized from free VRAM (12,064 slots, up from 6,078 at the same VRAM); warm list of the most-used experts per layer; misses 24.8% to 11.8% | 37.5 to 24 (22..30); 42 to 24 in the same job | `r3a-ab20-4arms.txt` |
| r2 | fused launches (34 to 25 per layer); router top-10 on the device with a doorbell | 24 to 23 (21..26); doorbell alone 23 to 23 | `r2-ab20-main-vs-fused.txt`, `r2-ab20-fused-vs-doorbell.txt` |
| r3b | Q2_0 unpack vectorized; SSM delta kernel in four groups | 22 (21..28) to 18 (17..22) | `r3b-ab20-main-vs-final.txt` |
| r3c | two rows per wave for K-quant lane types (Q3_K, Q6_K, Q4_K, IQ4_XS; Q5_K was slower and went back) | 19 (17..32) to 17 (16..19) at the first commit; 18 (17..25) in the final binary's gate job | `r3c-ab20-main-vs-kq2.txt`, `r3c-gate-20x32.txt` |

Three things to read before trusting the third column. First, "ms/token" is the
engine's profile line: all step time divided by all tokens, prompt included,
as an integer. Later lanes use the generation-only timer, which reads higher on
the same engine family: plain decode 22.07 to 20.71 after a later lane's
launch fusions, 20.0 in the attention lane's 64-token runs. I have not
isolated the three milliseconds between the instruments, so "17" means 17 on
the profile line of this gate shape, and a generation-only reader should
expect about 20. Second, the rounds ran in separate jobs, and the seams show:
r2 ended at 23 and r3b's baseline read 22; r3b ended at 18 and r3c's read 19.
Third, identity varied. Moving float work to the device in r1 swapped one
token on each of 2 prompts; r3a and r2's fusions kept all 20 byte-identical;
the doorbell and r3b kept 19 of 20 and the first K-quant step 16 of 20,
because a changed summation order flips a token at a near tie. Where bits
move, the gate is agreement against a control: 99.06% at the start and 99.38%
at the end, against 98.91% for llama.cpp's own CPU backend (see the gate
section below).

The biggest step was r3a, and it did what its prediction said (misses 11.8%
against a predicted 13%). The two rounds that taught the most are the two
whose predictions were wrong.

**r2 predicted 23 to 19.5 and measured 23 to 23.** The device router removed 48
router downloads and syncs per token and took launches from 1371 to 1323, and
the time did not move. A kernel trace said why: kernel busy time went from
17.88 to 18.55 ms/token, because one block doing the softmax and top-10 costs
about what the host loop and round trip cost, and kernel time was about 78% of
the untraced 23 ms either way. The 5 ms of gaps left was host enqueue time for about 1320
dispatches, not sync latency. The doorbell also flipped one near-tie on 1 of 20
prompts, and it bought nothing. The trace that explained it moved the next
round from launch count to kernel efficiency.

**r3b found out that the layout was not the limiter.** That trace had the Q2_0
expert kernel moving about 660 MB per token at about 147 GB/s on a card with
960 GB/s. A different rows-per-wave layout moved it from 149 to 147 GB/s. The
cause was the unpack: each 16-wide dequantized vector was built from 16 scalar
inserts, so the lane was bound by issue rate and no load layout could help.
Unpacking the four 2-bit fields with vector shifts took the Q2_0 slot and dense
lanes from 5.01 to 2.21 ms/token and about 332 GB/s, short of the predicted
450. A kernel at 15% of the card's bandwidth under two layouts is not waiting
for bytes.

Three later attempts did not pay. An MTP speculative-decoding window, exact on
20 of 20 prompts, ran at 1.02x (20.61 to 20.21 ms/token; 0.55x to 1.71x per
prompt) because a 4-row GEMM launch costs 2.2 to 3.6 times its 1-row sibling.
Computing missed experts on the CPU was slower than copying them (one prompt,
box under load: 18.2 ms/token plain against 22.8, 35.9 and 29.8 with up to 2,
4 and 8 missed experts per layer on the CPU). A hipGraph replay of the SSM
stretch landed within 0.2 ms of plain decode on 4 prompts and was killed. The
launch fusions that did land gave 1.066x.

## At 16K the experts were not the problem

I expected the next lever at short context: launch folds, the router's host
path, miss bytes. A kernel trace (`rocprofv3`, 20 prompts) bounded all of them.
Per token it showed 1244 dispatches and kernel busy of 10.86 of 23.37 ms under
the tracer (46.5%); the rest was 4.17 ms of tiny gaps, 2.52 ms of mid gaps,
5.83 ms of host waits and 3.02 ms of memory copies. A few milliseconds each.

At a 16K context decode ran at 78 to 88 ms/token (87 to 94 under the tracer),
and one kernel, `amar_q4x_attn`, took 54.7 ms/token in the trace: 12 calls of
4.6 ms. It walked one key per thread over 24 workgroups, so its cost grew with
the context while the experts' did not. The totals line of that trace is
broken (it subtracts a 9-token run from a 41-token run and the prefill chunk
leaks in; the span comes out negative), so I used only the per-kernel line and
checked it against the microbenchmark of the old kernel, 4.7 ms per call at
16384 keys.

The replacement is three kernels. The scores are independent per key, so they
run on a grid of KV head by key chunk of 256, with the K tile in shared memory
and the 12 query heads of a group sharing it. The softmax keeps the old
reduction tree. The weighted sum is split by output column, one thread per
output element, so every element still adds its keys in the old order;
splitting it by key would regroup the additions and change the rounding. That
is why the check can be a byte test and not a tolerance.

The first version was slower than the kernel it replaced: 5565 us per call
against 5040 at 16384 keys (1.10x), and 6.8x slower at 256. A fully unrolled
body of about 50 KB of code gave a cold instruction cache and a 285 us floor
at two blocks, and a serial load-then-add loop in the output kernel took
3939 us. A runtime loop over d-slices and 32 loads batched ahead of the
in-order adds fixed both. On a clean tree the final kernel reads 515 us against
4674 for the old one at 16384 keys. It wins from 512 keys (70 against 103 us)
and loses at 256 (64 against 51), so the default threshold is 512 tokens and
short context is untouched (20.006 against 20.041 ms/token). The ms/token
figures below are the generation-only timer.

| check | result |
|---|---|
| byte test, old vs split kernel, 9 lengths from 1 to 16384 | 0 of 6144 bf16 outputs differ at every length |
| same-job A B B A, two 16384-token prompts, 64 decoded ids, lane run | 77.90 to 27.42 ms/token, ratio 0.3520, spread 0.6 to 1.2% |
| same A/B, rerun on a clean tree (`dirty=0`, rebuilt engine) | 77.28 to 27.42 ms/token, ratio 0.3549, spread 0.2 to 1.3% |
| token ids across the four runs of each A/B | equal on both prompts |
| 16000-token generation over HTTP, mean | 48.1 to 20.2 ms/token |

I froze the prediction before the run: B at 33 to 45 ms/token, ratio 0.40 to
0.55. It missed on the optimistic side. Attention fell from 54.7 to about 6 ms
per token and the other kernels cost about 21, not the 31 I had assumed.

## What a correct gate looked like

Token-for-token equality with llama.cpp does not work on this model, and the
gate says so with a number. The reference is a llama.cpp server run greedily
over the prompt. The control is llama.cpp's CPU backend, teacher-forced on the
reference's own ids. Ours is teacher-forced on the same ids, and the bar,
frozen before the runs, is ours at least the control minus 2 points. Ours read
99.06% against a control of 98.91% at the start of the chain: the CPU backend
disagrees with the reference run on about 1 token in 90, and an equality gate
would have failed one llama.cpp configuration against another.

Three rules from the gate article carried over. Every timed arm prints the
parameters it ran with (`attsplit 0` and `attsplit 512`, the engine's hash),
read back from the running process. Identity is checked on every timed run. A
run counts only with its PASS word next to the number, because an early exit
prints nothing else. One rule did not carry over: the engine under test prints
its own `gen ms/token`, so the scope check of that article is absent here. The
numbers are backed by ids equal on every run and a second instrument, the
kernel-busy time of the trace. The new rule was the floor: no test below a
16384-token window or a `max_tokens` of 16000.

At the floor, the HTTP gate streamed 16000 ids equal to the ids of the stdin
run, the streamed text equalled the detokenized ids, and a cancel stopped the
engine at 148 ids. The 16K agreement gate used two prompts of 16,384 tokens:
ours 96.88%, control 96.88%. A third arm fed our engine its own greedy ids and
had to read 32 of 32, which it did on both prompts; that catches a broken
harness, not a broken model. My frozen band for ours was 97 to 100%, a miss by
0.12 points; one token is 3.1 points at 32 tokens, so the band was finer than
the gate.

What is not proven:

- **Two prompts.** The 16K agreement gate and the 16K A/B use two prompts, not
  20. The 20-prompt medians of the rounds are at short context.
- **A memory spike with no cause.** In 2 of 6 chunked 16K runs the driver's GTT
  (host memory the GPU maps) spiked to 15.2 and 4.2 GB for about 7 seconds with
  no change in throughput. Prefilling 16,640 tokens in one forward is not
  usable: GTT reached 12.3 and 16.4 GB and one of three runs took a GPU memory
  fault. 16K runs therefore require 8192-token prefill chunks, with peak VRAM
  at 23.4 to 23.5 GiB of 24.
- **Greedy only.** The HTTP path answers sampling, penalties and logprobs with
  an error line. Its gate compares the stdin and HTTP runs of the same binary;
  old against new attention rests on the byte test and the A/B.
- **A static warm list.** It came from one trace of one text; the hit rate on
  other domains is not measured, and the gate prompts are short.

## What this means, and what is still open

On this box, a 66.4 GB model with 2% of its experts active per token decodes at
17 ms/token on the profile line, about 20 on a generation-only timer, and 27.4
on that timer at a 16K context. It got there by letting RAM hold the experts, the card hold a
cache of them and a pinned bus move the misses, and then by measuring which
part of each round was bytes and which was instruction issue. Nothing here
shows the same arrangement for a less sparse model or slower RAM. The limit I
can name today is the other end of the context: filling 16,384 tokens took 123
seconds of prefill on one prompt (7.5 ms per token; 5.1 to 8.4 across the
runs), and two of six runs still spiked host memory for a reason I have not
found.
