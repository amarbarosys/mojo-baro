# Cross-family fusion with latent talk, from the GUI (2026-12-02)

Ask (Mario, 2026-12-02): fuse models from different families (Qwen3.5, Llama, Gemma, ...) and they
communicate in latent space; a user sets it up from the web GUI. Supersedes phase 6 of
`docs/plans/2026-11-30-fusion-program.md` (that phase assumed one shared vocabulary).

## Untrained cross-family latent fails; a small trained bridge is the path

| claim | receipt | consequence |
|---|---|---|
| raw hidden handoff across models fails: 24-27/120 vs text 79/120 | E8, `~/Brain/research/2026-11-19-family-latent-merge-index.md` | no untrained cross-family arm as a product path; it stays a control row |
| trained KV translator across 6 families: +40% vs text, < 50M tokens, < 1 GPU-day | 2610.15095 SwaT | the bridge is trained, per receiver, small |
| C2C: fuse-both + residual 44.88 vs replace 20.70; ~300 steps reach final accuracy | latent `fuser-training.md` | keep the receiver's own state, add a gated read of the sender |
| cross-family KV sharing without training collapses to the floor | 2610.22026 | same |
| final hidden is 29-136x the input-embedding norm | latent `bridge-design.md` | norm-match before any injection; read the penultimate block |
| different vocabularies: no per-token logit sum | DeePEn 2404.12715 (relative space), C2C string alignment | token fusion across families is a later, separate arm; v1 talks in latent, one speaker writes |
| no latent arm has beaten its text control | latent rule 1 | every latent arm ships with text, no-content and shuffled controls; GUI shows which one is measured |

## Shape

```
GUI "Fuse" panel ── members (any family), speaker, channel: text | latent | both
        |
baro-serve  model "fuse:<name>"  (serve/src/fuse.rs, coordinator)
        |
  member engines (one process per family: engine.mojo qwen35, spark llama/gemma)
        |  1. each member reads the prompt, thinks (own template, own vocab)
        |  2. member exports layer-L hidden rows for its think span       (hid dump)
        v
  bridge B_{member->speaker}: norm-match + gated cross-attn adapter, hub-and-spoke (one per member family into the speaker)
        |  3. bridge output = soft rows in the speaker's embedding space  (.bemb)
        v
  speaker engine: prompt + "embeds" soft prefix (+ optional text summary, discrete channel for names/numbers)
        |  4. speaker writes the answer; tokens stream to the GUI
```

Hooks that exist today: `embeds` request field (`.bemb` soft rows, `serve/engine.mojo:945`), `hidden` per
generated token (`serve/PROTOCOL.md`), multi-engine router (`serve/src/bin/router.rs`). Missing: mid-layer hidden
dump on every engine, spark `embeds`/`hidden`, the coordinator, the bridge trainer, the GUI panel.

## Phases

| # | item | done when (the way a user meets it) | size |
|---|---|---|---|
| X0 | coordinator, text channel only: `fuse:<name>` model in baro-serve starts N member engines of any family, members answer, speaker gets their text (mixture of agents); preset file `profiles/fuse/<name>.toml` | GUI chat with `fuse:qwen-llama` (Ornith-9B + Llama-3.1-8B) answers; VRAM read back | M |
| X1 | GUI Fuse panel in `serve/web`: add member from the model list, pick speaker, channel, weights; save as preset; each member's think shown folded; badge "measured / unmeasured" per preset | panel used in the browser, preset saved, chat answered | M |
| X2 | hidden dump at layer L for prompt + think rows, both engines (`hidden_layer` field), spark gets `embeds` | byte test: dump row == host oracle row at L, both engines | M |
| X3 | bridge trainer (`training` protocol, resumable): pairs aligned by string coverage (C2C rule), receiver frozen, CE on the speaker's continuation, norm-match, gate tanh(1) init | loss falls on held-out pairs; shuffled-sender control does not | L |
| X4 | latent channel live: coordinator runs bridge (GPU), writes `.bemb`, speaker reads it | GUI chat with channel=latent answers; bridge file named in the reply metadata | S |
| X5 | gate, bar frozen by commit before the run: speaker alone, text channel (X0), latent, latent shuffled, latent no-content, latent norm-matched random, on held-out GSM8K + multi-hop, 16K window, max_tokens 16000 | receipts in `exchange/receipts/xfuse/`; GUI badge flips to measured for arms that pass | M |
| X6 | winner becomes the GUI default preset; BASELINE, Brain, LocalTraining wiki lines | one GUI chat with the default preset | S |

## First pair

Ornith-1.5-9B (qwen35, speaker) + Llama-3.1-8B-Instruct (llama, member): both on disk, both families served,
strong-into-weak risk is low (similar size). Second member: Forge-1 Gemma-4-E2B. VRAM: two engines need
`pack-fit` with measured free VRAM before X0 runs; int8 KV when f32 does not fit at 16K.

## Rules for every lane on this plan

- No run under 16K; every GPU step under `gpu-wait run --timeout`, env inside the queued command.
- Confirm by hand, then script, then run, then read the result; never guess an interface.
- Before changing state, name its readers (baro-serve clients, lane-easy's `baro serve`, web cache `sw.js`).
- A dry run that stopped before a step proves nothing about that step.
- Latent arms carry their three controls; a bar missed is reported, never re-cut.
