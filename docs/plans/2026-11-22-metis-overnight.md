# Metis overnight round, 2026-11-22 (Mario's brief, boss pane runs alone)

## Goal (Mario, verbatim intent)
In-house model close to frontier knowledge and capability, with full tool parity (baro.apk + mojo-baro), that sleeps,
learns and memorizes; stress the latent capabilities; two Metis working together passing KV/latent cache.

## Mario's directives (2026-11-22 ~02:00)
1. Next training: maximum tool parity with baro.apk tools AND mojo-baro (one tool list: calc, skill_read, run_js, brain_ask, web_fetch).
2. Avoid all past mistakes (rules.md, SINDEX, LocalTraining README lessons: lr <= 1e-4 on restart, cap 2 HIP jobs, read-back
   every arm parameter, bit-equal double evals, no run under the 16K floor for serve gates, receipts copied).
3. Full training ~1.1B tokens.
4. NCM style (block-NCM) keeping CoT, tools, everything good; F1 (VQ-VAE exactness), F0 (warm vs cold generator),
   F3 (NCM speed in spark + baro.apk) code built by me.
5. Neuron surgeries and implants, also WHILE the model sleeps; dream manipulations; SkillOpt used more.
6. Sleep and dreams (A6/A7 line, A3 app rows).
7. Overnight batch training in 10-minute batches; monitors mandatory; wavewait, corewait, heaptide between batches to optimize.
8. Decide alone; if unsure, test all variants and keep what serves the goal.
9. Two Metis together passing KV latent cache (latent skill, LatentOS).

## Answers (AskUserQuestion, 2026-11-22)
- Transcripts: scrub (secret scanner + redaction), then include; drop files that fail.
- Size: may grow if better (test a warm-grown wider/deeper variant, keep the winner by gates).
- GPU and system: whole box is mine tonight (Mario closes the other pane).
- Phones: Flip4 R5CTB2LHPDE only.

## Plan (order; each stage has bars frozen by commit before it runs)
- P0 data: encode fresh wiki6g text (never-trained part) + papers text + Brain notes + formulas + scrubbed transcripts +
  tool/app rows with the x4096 tokenizer into one u16 mix; counts and dedup vs held-out gates recorded.
- P1 fallback AR continued pretraining on the mix (warm from params.f32, lr <= 1e-4, 10-min resumable chunks, gates per chunk:
  bpb, toolgate, app check with app names). Runs first so a better Metis exists whatever happens to NCM.
- P2 grow variant: warm-grown Metis (more layers/width, function-preserving init) vs P1 at equal GPU minutes.
- P3 F1: VQ-VAE trainer (Mojo) on x4096 ids; bar tool calls 100% byte-exact, text >= 99.9%.
- P4 F0: NCM generator trainer, warm (Metis blocks) vs cold, equal steps.
- P5 F3: block-NCM decode in spark + speed on host and Flip4.
- P6 sleep on the winner: A3 app rows on the expert setup; surgery/implant during sleep (implant keys round 2); dream
  manipulation arms; SkillOpt on the dream/teacher prompts.
- P7 two-Metis KV handoff test (latent skill bench, same-arm control).
- Every stage: Brain + LocalTraining wiki line same turn, model card for any new version (amarbaro-card model-card).
