# Prereg 2026-11-21: Metis 72.6M on tokenizer x4096 (BPE across spaces) and its K1 kernels, same text as the 400M round

Claim under test: the same 72.6M model, trained on the same text but with 14% fewer ids and the K1 flash kernels, reaches at
least the 400M round's bits per byte in less GPU time. Frozen before the first update.

## Changes against the 400M round (73ce2ac)
- Tokenizer x4096: lane-tokv3 03e8cd1 bpeq stage 2 from 4096 ids, V 8192, gate 7/7 (0e01297);
  `~/.cache/baro/metis/tok/x4096` (tokenizer.json sha256 36fbde8c0a73b36c, q.vocab 23c6f3ff1e7312f1).
- Corpus: the same text. tokq wiki ids [100M, 430M) decoded (partial first and last line dropped, 1,173,354,752 bytes) +
  the proto2 mix text last, re-encoded, round trip byte-exact: 337,429,611 ids (400M round: 401.5M).
- Kernels: lane-metis-kern 097bdcd, `q2048k1` (sha256 d19f39433cf8f28c) and `q4096k1` (7de54ad882338047), params
  byte-equal to the part-1 trainer over 2 updates (report `docs/lanes/2026-11-21-metis-kern-part2-report.md`).

## Fixed
AdamW lr 3e-4, warmup 30, WSD cool 0.2, zinit, QK-norm, 16,384 ids per update, 20,595 updates, S2048 to update 16,476 then
S4096, one seed. Chunks of about 5 minutes; between chunks at most one optimization, kept only with byte-equal params on a
short arm and a same-job A/B.

## Predictions (bars = the 400M round)
1. test_bpb (last 0.5% of ids, the proto2 tail in both runs; spans differ slightly) <= 1.294.
2. toolgate used >= 55 of 56. 3. LAMBADA acc >= 0.099, ARC-E >= 0.322, PIQA >= 0.547.
4. Template parity PASS with pre-type superbpe. 5. Update time < 61 min.
Per-token perplexity is reported, not compared. No kill line.

## Results
Run 2026-11-21 05:27-06:22, 11 chunks of about 300 s (q2048k1 to 16,476, then q4096k1), resumed byte-identically
from each save. Gates `.work/mx/gates.sh`, model `.work/mx/gate/metis-73m-x4096.gguf` (pre-type superbpe).

| # | prediction | bar | result | verdict |
|---|---|---|---|---|
| 1 | test_bpb | <= 1.294 | 1.2951 | MISS (+0.0011) |
| 2 | toolgate used | >= 55/56 | 50/56 (brain 19/20, js 26/30, web 5/6) | MISS |
| 3 | LAMBADA acc | >= 0.099 | 0.1083 | PASS |
| 3 | ARC-E acc | >= 0.322 | 0.3152 | MISS |
| 3 | PIQA acc | >= 0.547 | 0.5424 | MISS |
| 4 | template parity, superbpe | PASS | PASS 2/2 | PASS |
| 5 | update time | < 61 min | 52.2 min (3,132 s) | PASS |

- Step time: S2048 163 -> 143 ms per update over the first four chunks with no change (warm-up), S4096 169 ms.
- Per-token perplexity on the proto2 tail (llama-perplexity, c 4096): 28.17 (400M round 20.48); tokenizers differ, not
  compared.
- ARC-C acc 0.166 (400M round not in the bars).
- Toolgate row 42 ("board vs reality"): 223 brain_ask calls in one message, history 79,378 tokens > the 4,096 context.
  The first gate run aborted there; harness fixed in 51ca2cd (a failed turn is a failed row), rerun scored above.
  Calls: brain 242 for 20 questions (400M round: 20).
- Reading: 16% fewer ids and 15% less GPU time reach the same bits per byte within 0.1%; the claim "at least the 400M
  round's bpb in less GPU time" is not met on bpb by a small margin and is not met on tool use. The new failure mode is
  repeated tool calls in one message.
