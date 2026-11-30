# Fusion round 1 preregistration (2026-11-30)

Plan: `docs/plans/2026-11-30-fusion-program.md` phase 4. Frozen by commit before the first run.

## Arms

25 arm files `bench/fusion/arms/r1/a01..a25.arm`, one model (Ornith-1.5-9B Q4_K_M kq pack, pack_sha256 40a4e5ee...),
members = personas (system prompts) of that one pack, one `baro-serve --parallel 8` server for all arms.
Tasks: GSM8K test items 1-30, ARC-Challenge test items 1-30 (fixed order), thinking off except a22/a23,
greedy except a19/a20 (vote, T 0.7) and a21 (fused, T 0.7). max_tokens 16000, TMAX 20480.

## Controls

- a01 vs a02: same arm twice. Any difference = nondeterminism; it sets the noise floor of every comparison.
- a03 (two identical plain members): must equal a01 item for item (fusion identity on the real path).
- a19/a20 (self-consistency, k plain samples, majority vote): the non-fusion baseline at equal row count.
- Best single member = max(a01, a04, a05, a06) per task; a fused arm "wins" only against that, not against a01.

## Predictions (frozen)

1. a01 = a02 = a03 on every item (exact). If not, round 1 stops and the engine path is debugged first.
2. a07/a08 (trio) >= best single member on GSM8K, by 0 to +2 items of 30. Most likely outcome: tie.
3. a13/a14 (persona minus plain contrast) <= a04 on GSM8K: a same-model contrast removes shared reasoning mass.
4. a15/a25 (contrast against a careless persona) >= a01 by 0 to +2 items (contrastive decoding, amateur = persona).
5. a20 (vote 5) >= a07 (fused trio): output-level voting beats token-level fusion of one model's personas.
6. a16 (eight members) <= a10 (five): more same-model personas add noise, not diversity.
7. a22 (thinking on) > every thinking-off arm on GSM8K by >= 3 items.

## Bar for round 2

The top 5 arms by (GSM8K + ARC) correct, plus the best single member and a20, go to round 2 on 300 + 300
held-out items (GSM8K 31-330, ARC 31-330). A claim needs the paired lower 95% bound above 0 there.
N = 30 per task here is a screen: differences under 3 items are not read as effects.

## Not in this round (named, not silently dropped)

Cross-pack members (9B + 27B, Ornith + Qwythos), the latent KV-fork arm, and learned weights: phase 6, they need
the two-engine step protocol. Thinking-on fusion beyond a23.
