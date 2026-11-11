# q4x-host step 1: where the GPU idles in plain decode

Trace `bench/q4x-rows-trace.sh` (rocprofv3 kernel + memory-copy trace), engine sha cbde07be7b8f61ab = main d181a44, prompt p03-story,
NG 33 (32 decode tokens), `Q4X_TMAX=16384`, warm list, one gpu-wait job; table by `bench/q4x-gaps.sh` (gap between consecutive kernel
dispatches, bucketed by the kernel before it). Receipt: `exchange/receipts/q4x-host/gaps-base-ng33.txt`. The tracer perturbs launch
gaps; the earlier 63-token trace (`exchange/lane-q4x-rows-report.md`) gives the same bucket shares.

GPU idle 656 of 1091 ms = 20.5 ms/token (60% of wall; kernel busy 14 ms/token).

| bucket (gap after) | gaps | ms/token | what it is |
|---|---|---|---|
| router, gap > 50 us | 599 | 11.31 | expert-miss DMA: 3 SDMA copies (gate, up, down; 460,800 B each) per missed expert, back to back on the main stream, ~150 us each (3.1 GB/s); one miss 451 us, two 840 us, three 1413 us |
| ffn (token boundary) | 32 | 3.85 | host between tokens: logits download, 248k-element copy loop, host argmax, next step enqueue |
| gemm | 11647 | 2.43 | launch floor, 6.7 us mean |
| router, gap <= 50 us | 937 | 0.58 | layers with no miss: host grouping + staging copy, 20 us |
| hcdown, gnorm, hcup, fmv, rest | | 2.3 | launch floor, 4 us mean |

Top host call sites (existing `prof` counters, enqueue time, ms/token): hc_mix 0.94, ssm_layer 0.56, attn_layer 0.20, ffn fetch + upload
0.79, ffn gemm enqueue 0.76, ffn router wait + grouping 34.9 (this one is the wait for the GPU to finish the layer, not host work).
Host enqueue work is about 3.3 ms/token; the idle is DMA latency and the token boundary, not host compute. The `enqueue_copy` of a miss is
asynchronous and costs the host about 20 us.

Largest bucket: the miss DMA chain, 11.3 of 20.5 idle ms/token. Second: the token boundary, 3.85 ms/token.
