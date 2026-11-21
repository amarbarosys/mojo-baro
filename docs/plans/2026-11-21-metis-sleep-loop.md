# Metis sleep loop: the full cycle of arXiv 2606.03979 Figure 1 (plan, 2026-11-21)

Today's lanes run one-shot rounds (sleep A0-A3, Kaggle K4-K6, sleep-trainer). The figure is a **cycle**: the model works
(active phase), its fresh experience sits in fast memory, a cut point starts sleep, sleep grows and refines parameters,
the consolidated model goes back to work. Full potential = close that loop on our own stack, every night.

```
 ACTIVE PHASE (phones + host)           SCISSORS                SLEEP (hercule XTX, Kaggle P100)              BACK
 baro.apk on Xiaomi + Flip4 ─┐          cut when:               CONSOLIDATION                                  merged
 tools/baro serve (host)     ├─► session log  - N new sessions  fragile tokens -> new low-rank expert(s)      Q8_0
 metis-chat toolgate runs ───┘    (KV/fast    - charger + night  per tool family = specialists, router         gguf
                                   memory)    - error rate up    teacher = pre-sleep Metis (knowledge seeding)  -> phones
                                                                 + imitation reward, then prune fast experts    -> serve
                                                                DREAMING
                                                                 self-made tasks on weak tool families,
                                                                 random expert per dream (synthetic routing),
                                                                 checker reward, ReST-EM keep, gate or rollback
```

## Pieces, mapped to what exists

| figure box | ours | state | missing work |
|---|---|---|---|
| Input streams / Active interface | baro.apk sessions (11 app tools, harness H2/H3/H4/H6), host serve, toolgate | runs | session export: each turn with tool calls, results, checker verdict, user correction (w04, S) |
| Fast short-term memory (KV cache) | spark capture (BARO_CAPTURE), per-token loss | tools exist | "fragile tokens" = tokens of the day's sessions with high loss or a checker fail; selector (S) |
| Scissors (cut point) | none | missing | scheduler iTool: cut on N sessions or error-rate rise, run only on charger at night (S) |
| Low rank -> MoE -> specialists | sleep-trainer lane (FREEZE, rank-r experts, router, KL, merge) | in work (w0X:p5) | one expert per tool family = specialists; router-free arm for phones (amendment 1) |
| Knowledge seeding + imitation | KL to start model (sleep-trainer item 4) | in work | imitation term: student completes teacher prefixes, reward = checker + edit distance (M) |
| Synaptic pruning | none | missing | after a cycle, fold kept experts into the base and reset the expert slots (S, uses merge) |
| Dreaming: synthetic routing, random experts | K6 / sleep A2 gated dreams | prereg frozen | dream generator aimed at the families that failed in the day's sessions, not uniform (S) |
| RL refinement | ReST-EM keep filter | prereg | checker-rewarded GRPO arm once ReST-EM is measured (M) |
| Consolidated parametric memory | merged Q8_0 -> w04 8-case gate -> phones | path exists (9172c90) | push + rollback on the phones when the gate fails (w04, S) |

## Cycle gate (every night, frozen numbers per cycle)
- No forgetting: test_bpb rise <= 0.2% vs the cycle's start AND <= 0.5% vs the fixed original release (anchor; a fresh
  0.2% per night compounds to ~6% in 30 nights, codex review), ARC-E / PIQA / LAMBADA within seed noise.
- Gate, training and confirmation use separate family manifests (template/intent ids, not only exact dedup); the
  promotion set is never the confirmation set; future-session data confirms.
- Nightly automation only after two manual cycles show learning, retention of the earlier family, and a real rollback.
- Learned: the day's failed families improve on held-out phrasings; one tool family held out per cycle for transfer.
- No harm: toolgate 56 not below the previous cycle; runaways 0 on the phones with the shipped harness.
- Fail -> keep yesterday's Metis on the phones (rollback), log why.

## Order (each step after the one before passes)
1. Results of the running arms: sleep A0-A3 (XTX), Kaggle K4/K5a (P100), sleep-trainer gates. They pick dense vs expert.
2. Session export in baro.apk + fragile-token selector + scissors scheduler (no GPU).
3. First full cycle by hand: one day of phone sessions -> sleep -> phones, cycle gate.
4. Automate as a nightly job (gpu-wait, charger check, rollback), then specialists per family, imitation term, GRPO.
Not claimed: any gain. Prior: plain self-distill gave no signal twice here; only gated, grown, targeted sleep is new.
