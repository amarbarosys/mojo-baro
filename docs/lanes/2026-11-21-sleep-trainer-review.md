# Review request: lane sleep-trainer (2026-11-21)

Read `docs/lanes/2026-11-21-sleep-trainer-report.md` (worktree /home/mario/Projects/mojo/mojo-baro-lanes/sleep-trainer,
branch lane-sleep-trainer). Code: `miniagi/latent/lora.mojo` (expert math, kernels, layout, fold),
`miniagi/latent/lmodel.mojo` (xf / xbw / xrf / xrb hooks and every `frz` guard in fwd_seg / bwd_seg / step),
`miniagi/latent/run.mojo` (args, teacher pass, clip, Adam, ckpt, merge, xfd oracle). Gates: `miniagi/latent/xpert-gate.sh`.

Questions (answer in a file next to this one):
1. Does any claim in the report go beyond its receipt (gates table, speed table)?
2. Is any base weight-gradient write left unguarded under frz in lmodel.mojo (the end-of-run all-zero check would catch it,
   but name the line if you see one)?
3. Is the K5b router ("router over {base path, expert}" = softmax over [base, expert] logits, base option = no delta)
   a faithful reading of the prereg, and does the twin need anything else to match (init, scale, wd on experts)?
4. Is excluding top-k from the finite-difference oracle sound, and is the bf16-vs-exact compare enough for it?
