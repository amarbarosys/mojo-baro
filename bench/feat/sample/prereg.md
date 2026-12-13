# Preregistration: lane features, sample (T1), 2026-12-02

Frozen by commit before the first engine run of `bench/feat/sample/check.sh`, `bench/feat/sample/cost.sh` and
`bench/gemma4-serve.sh`. Deviations are written to the report, never edited here.

## What is claimed, and by which kind of check

| Claim | Kind | Check | Bar |
|---|---|---|---|
| Device shaping masks equal the independent float64 oracle as sets (sigma, typical, XTC), adds bit-equal, Td within 1e-4 relative, scaled row bit-equal | exact, no agreement bar | `kernels/test_logit_shape` on real rows | 0 mismatches on every row and config; one known-bad case per checker rejected |
| PSV bias within 2e-4 * max(1, s) of the oracle; vote equals the oracle winner; scale 0 bit-equal | exact / tolerance | `kernels/test_fuse_psv` | as stated in the test header; 3 of 3 mutants caught |
| With every new field absent or at its off value, ids and the done-line `path` word equal the base binary built from 652dcfd | exact | `check.sh` inert arm | 20 of 20 prompts, three arms (sampled, greedy, every-field-off) |
| Every armed stage changes the output | falsifier | `check.sh` per stage | changed >= 1 of 20, done line carries the stage word, banned token never seen in the bias arms |
| Gemma-4 temperature 0 through the new sampler equals the one-shot greedy ids | exact | `bench/gemma4-serve.sh` | ids equal |

Stages that change the output by design (every armed stage) have no agreement bar: the question is whether the
parameter is live, not whether the text is unchanged. No quality claim is made for any stage.

## Window and length

Fixed N = 64 ids per request, compared id by id (the `bench/min16k.sh` exemption for fixed-length id comparisons),
`BARO_TMAX = 16384`, `max_tokens` 16000 on every HTTP request of `bench/gemma4-serve.sh` (generation ends at EOS).

## Cost predictions (frozen before the cost run)

Cost per token of a stage = (armed - control) ms per generated token, same engine process, same job, request pairs
alternating (control, armed), 20 prompts, median of per-prompt values, N = 64 ids, T 0.7, `spec` false. Decode of the
control is about 7.7 ms per token on the q4 pack (130 tok/s), so 1 percent is 0.08 ms.

| Stage | Predicted cost per token | Why |
|---|---|---|
| bias (merged list, one add launch, uploaded once) | < 0.03 ms | one 256-thread launch, no sync |
| dry (token tail copy, one sync per token, Z algorithm host side) | 0.15 to 0.6 ms | one host sync (about 0.1 ms) plus a window of up to 4096 tokens on the host |
| sigma (three row passes in float64) | 0.10 to 0.30 ms | 1 MB row, three passes, one workgroup |
| typical (stats, four radix passes, tie pass, removal pass) | 0.30 to 0.90 ms | about nine passes over 1 MB with LDS atomics, one workgroup |
| xtc | 0.10 to 0.30 ms | stats, count, argmax, removal |
| dyn | 0.10 to 0.30 ms | stats and one scale pass |
| dola (one extra final-norm + head GEMV, one row copy, one mode-3 fuse) | 0.8 to 1.6 ms | the head weights are about 1 GB at q8, read once more per token |

A miss is reported as measured and optimised; there is no adoption bar.

## DoLa

Layer wiring is checked at engine level in `check.sh`; the early-logits row against a host oracle on the dumped layer
row needs a host q8 head oracle that does not exist yet and is reported UNVERIFIED. Bars frozen here, before the first
DoLa run:

- Greedy, `dola_alpha` 0, `dola_beta` 0.1 (row 0 = log-softmax of the final row under the plausibility cut): ids equal
  the greedy base ids on at least 19 of 20 prompts. The head runs as an m = 2 GEMM instead of m = 1, which sums in a
  different order, so a near-tie may flip; every miss is listed and read against a same-arm control.
- Sampled, `dola_alpha` 1.0: at least one of 20 outputs differs from the control (the early row is live), and
  layers 8 and 24 give different outputs on at least one prompt (the layer index is read).
- `dola_layer` -1 or absent: part of the inert arm (20 of 20 ids and `path` equal to the base).
