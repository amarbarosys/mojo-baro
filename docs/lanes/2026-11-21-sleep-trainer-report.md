# Lane sleep-trainer report (2026-11-21)

Brief: `.work/brief-sleep-trainer.md` (boss w0T:p2). Goal: the Metis Mojo trainer can run the faithful sleep paper
(arXiv 2606.03979) on the XTX: frozen base, low-rank experts, router, distillation, merge/export, fast LoRA rounds.

## Results first

- The trainer now runs the paper's consolidation step: a frozen base, a rank-64 expert on gate/up/down (optional o-proj),
  a router over {base path, experts}, KL to the frozen start model in the same update, and merge or expert-only export.
- Every brief gate passed (table below). The expert path costs nothing when off: main's binary and the new one give
  byte-equal params after 50 updates of the default metis-train.sh run, and B = 0 gives byte-equal step-0 logits.
- Speed is the weak result. A frozen base with a rank-64 LoRA runs at 142 ms per update against 163 ms for the dense
  fine-tune the sleep lane uses now (-13% end to end, 21 ms, 16,384 ids per update; one draw, and the dense arm read 156.7
  and 163.4 in two jobs). KL to the start model adds a forward: 208 ms. The split by kernel is from the profile, not end
  to end: the skipped base weight-gradient kernels summed to about 35 ms per update, the expert ops to about 40 before
  split-K.
- Memory: peak VRAM 11,233 MiB vs 11,706 for the dense fine-tune. The base Adam moments (581 MB) are gone; the expert
  activations take about 130 MB back.
- Merge: the folded router-free experts give the expert forward's logits to max |dlogit| 3.4e-5 (prereg K5a bar 1e-3).
  A routed merge is refused; routed runs export experts + router (boss DO 2026-11-21).

## What was built

| item | where | knob (run.mojo arg / metis-train.sh env) |
|---|---|---|
| frozen base: no base weight-gradient kernel, no base Adam state, no per-update gradient memset; the base's bf16 copy and transposes made once; layer 0's attention backward skipped (it only fed the embedding gradient) | `lmodel.mojo` (`frz` guards), `run.mojo` | `frz=1` / `FREEZE=1` |
| low-rank experts on w1 (gate), w3 (up), w2 (down), optional wo (o-proj); rank r, E per layer; A random, B = 0 | `lora.mojo`, hooks in `lmodel.mojo` fwd_seg / bwd_seg | `xr= xe= xt= xalpha=` / `XR XE XT XALPHA` |
| router per token on the FFN input, softmax over the top-k options, optional option "base path" (K5b: router over {base, expert}); per-layer route stats at every log line (`ROUTE`) | `lora.mojo` (`xrfwd_k`, `xrbwd_k`, `xrdw_k`, `xrdx_k`) | `xnull= xtopk= xrt=` / `XNULL XTOPK XRT` |
| always-on multi-expert (K6a, foldable) and held old experts (only the new one trains; weight decay undone each update) | `lora.mojo`, `run.mojo` | `xrt=0 xtrain=K` / `XRT XTRAIN` |
| distillation: (1 - w) CE + w KL(teacher \|\| student); teacher = the frozen start model on the same batch in the same update (frz: the base with experts off; else a kept copy of the init params) | `run.mojo` (teacher pass), existing `ce_kd_k` | `xkd=w` / `XKD` |
| experts alone: `m/experts.gguf` (shape line, layout, base np); `xinit=` loads it, fewer experts fill the first slots (the paper's added expert) | `run.mojo` `write_experts` / `load_experts` | `xinit=` / `XINIT` |
| merge: router-free experts folded into dense W (fp64 sums), a plain params.f32 for the existing qwen3 exporter; routed experts refused (input-dependent; boss DO 2026-11-21: export experts + router, no dense merge) | `lora.mojo` `fold` | `xmerge=PATH` / `XMERGE=1` (writes `m/merged.f32`) |
| checkpoint and resume with experts and their Adam moments; closure= scores with the experts | `run.mojo` `write_self`, resume block | automatic |
| gates | `xpert-gate.sh` (G1-G6), `resume-gate.sh XA=`, `zcmp.mojo` | |

Not built: cached top-k teacher logits from disk (the brief's alternative; the same-update teacher is the paper's form
and costs one forward); a router on the attention input (a routed wo is refused); a router load-balance loss; the
paper's RL imitation term and the dream generator (they live outside the trainer).

## The expert math (for the PyTorch twin, lane metis-kaggle)

Per layer and target W in {w1 gate, w3 up, w2 down, wo} (the trainer's forward is x W, W [in, out]):

    y = x W + s * sum_e g_e * (x A_e) B_e,   s = alpha / r (alpha defaults to r: s = 1)
    A_e [in, r]  stored as AT_e [r, in]   = PyTorch lora_A.weight
    B_e [r, out] stored as B_e [r, out]   = PyTorch lora_B.weight^T
    init: AT ~ U(-1/sqrt(in), 1/sqrt(in)) (kaiming_uniform a = sqrt(5), the PEFT default), B = 0

Router (routed runs only): logits = n2 R, with n2 the FFN input after the second rmsnorm and R [D, 8] (padded) =
router.weight^T; option c = column c. With xnull=1 option 0 is the base path (no delta) and expert e is option 1 + e.
g = softmax over the top-k logits (renormalised over the chosen ones), 0 elsewhere; one g gates w1, w3 and w2 of the layer.
R init N(0, 0.02^2). Unrouted: g = 1 for every expert.
Loss with xkd=w: per row (1 - w) CE + w KL(q || p) (forward KL, teacher q = softmax of the start model's logits on the
same batch, stored bf16), each row weighted 1 / (supervised rows) like the CE. The prereg's "CE + KL (weight 0.5)" is
CE + 0.5 KL: that ratio is xkd = 1/3 (2/3 CE + 1/3 KL = 2/3 of it); xkd = 0.5 is the 1 : 1 mix. Top-1 routing
(xtopk=1) renormalises one option to g = 1: the router then gets no gradient, so K5b uses all options (the default).
AdamW on the experts: the trainer's betas (0.9, 0.999), eps 1e-8, wd 0.01 (on A, B and R), one clip over expert (+ base)
gradients. Held experts (xtrain=K) get zero gradient and are copied back after every update, so weight decay does not
move them: a twin must skip their decay too.

`experts.gguf` blob `experts` (f32), per layer: R [D, 8] if routed, then per chosen target in the order w1, w3, w2, wo:
AT [E r, in] then B [E r, out]; expert e owns rows [e r, (e + 1) r) of both.

Arms of the K5/K6 prereg (amendment 1):
- K5a `XR=64 FREEZE=1 XKD=0.3333333`
- K5b `XR=64 XNULL=1 FREEZE=1 XKD=0.3333333`
- K6a round k `XINIT=<round k-1 m/experts.gguf> XE=k+1 XRT=0 XTRAIN=k FREEZE=1 XKD=0.3333333`
- K6b the same with the router on (`XNULL=1`, XRT unset)

## Gates

| gate | result | receipt |
|---|---|---|
| knobs off == main, 50 updates S512 b4 from zero (params.f32) | PASS byte-equal, 290,529,280 B | `.work/xg12/` (G1) |
| metis-train.sh default S4096 b4, 50 updates, main's binary vs new | PASS byte-equal | `.work/st/run/ident.log` |
| B = 0: step-0 logits vs the plain model, plain LoRA and routed {base, expert} | PASS byte-equal, 2048 x 8192 | G2 |
| gradient oracle (exact=1, per block central difference vs the backward, first and last layer, B random) | PASS worst 2.9e-3 routed + KL, 9.5e-4 plain + wo; zero blocks 0; planted x2 rejected | `.work/xg3b/` |
| bf16 expert gradients vs exact, per block (35 blocks) | PASS worst 0.016 (tol 0.05), x2 rejected; info: 0.069 on the L4 router at top-2 of 3 | `.work/xg6b/`, `.work/xg6c/` |
| frozen base: params.f32 sha after 20 updates == the start's; no base gradient written (g checked all zero) | PASS | G4 |
| two same-seed runs: experts byte-equal | PASS | G4 |
| resume with experts (routed, frozen, KL): 40 straight == 20 + interrupt + 20, save=10 == straight, wrong step count refused, init= without moments differs | PASS (experts blob compared) | `.work/xresume/` |
| merge: exact forward with experts vs exact forward of the folded params | PASS max 3.4e-5, argmax 2048/2048 | G5 |
| routed merge refused | PASS | G5 |
| K6a: second always-on expert next to a loaded one keeps the logits; xtrain=1 holds the loaded one | PASS byte-equal logits; held change 0.0, trained 5.0e-4 | G5 |
| merged params -> qwen3 gguf (standard exporter) | runs: 57 tensors, vocab 8192 | `.work/xg45/merged.gguf` |

Not gated: llama.cpp logits of the merged gguf (the exporter's own parity is the established path; the merged file was
not run through llama.cpp here). The finite-difference oracle cannot judge a top-k router (selection flips make the loss
jump at any eps); top-k is covered by the bf16-vs-exact compare and the a.e. gradient only.

## Speed and memory (S2048 b8 = 16,384 ids per update, the sleep lane's shape, 80 updates, 20 warm)

| arm (one job, same binary family) | ms / update | peak VRAM MiB |
|---|---|---|
| dense fine-tune (main's path) | 163.4 | 11,706 |
| frozen base + r64 LoRA on gate/up/down | 142.2 | 11,233 |
| + KL 0.5 to the start model | 208.2 | 11,507 |
| routed {base, expert} + KL 0.5 | 197.8 | (sampler read after the previous arm's memory: not valid) |
| earlier job: dense / frozen + LoRA before split-K / dense + LoRA / LoRA + KL | 156.7 / 161.2 / 192.3 / 222.0 | |

One draw each; dense read 156.7 and 163.4 in two jobs (two observations: no noise bound). Profile (rocprofv3, 12
updates): the 30 expert dW launches took 12.7 ms per update at M = E r = 64 (8-22 workgroups on 96 CUs); split-K 2
halved them. Left on the table: K-concatenation of the expert pair into the base GEMM ([x | u][W ; B]: no separate
read-modify-write of y and dx, about 16 ms of epilogues plus the N = 64 GEMMs; needs strided rms outputs, i.e. base
kernel edits) and a teacher forward cheaper than a full forward. DeepSeek (DeepThink + Search) ranks the same two first.

## Use

    # K5a, 600 updates from the x4096 params (the sleep lane's data line), merged params for the existing export
    SEQ=2048 BIN=<new2048> XR=64 FREEZE=1 XKD=0.3333333 XMERGE=1 LR=1e-4 WARMUP=0 \
      XARGS="init=.work/mx/run/m/params.f32 ecorp=EPIS.u16 emix=0.3 emixall=1" miniagi/latent/metis-train.sh DIR .work/mx/mx.u16 600
    miniagi/latent/metis-sleep.sh export DIR/m/merged.f32 OUT.gguf

## Partner review (codex, agy; files next to the review request)

- Both: the merge PASS is the exact trainer forward of the folded params; the merged gguf was written by the standard
  exporter but not scored in llama.cpp. Open.
- agy: block heads (`bheads`) and codex: the FQKV-without-DWG q/k/v dW wrote base gradients without a frz check. Neither
  path is compiled or reachable in the 7864319 build (NBH 0, DWG on; run.mojo refuses frz with block heads); both
  guarded (e3d6c46, fa375f5) and every gate re-run on that final binary.
- codex: the prereg objective is CE + 0.5 KL, not 0.5 CE + 0.5 KL: arms above use xkd = 1/3. Top-k needs its own
  check (selected ids and weights against a reference, ties, finite differences on rows whose masks hold, k = 1):
  not built; the full-softmax oracle and the bf16-vs-exact compare are what passed.
- Timing: one draw per arm; the 7 ms dense spread is two observations, not a noise bound.

## Lane state

Branch lane-sleep-trainer. Every gate in the table was re-run on the final source (fa375f5: split-K and both partner
guards): S512 binary md5 c453915c914358acc9744a8e3bcfb384, S4096 c037ce5c63bf..., main's base512 5d23c0bd0a61f372....
Logs: `.work/st/run/{g124,g3f,g6f,g5f,resume3,ident}.log`, outputs `.work/xg124/ .work/xg3f/ .work/xg6f/ .work/xg5f/
.work/xresume3/`. Final numbers: G1 byte-equal, G2 byte-equal, G3 worst 2.9e-3 / 9.5e-4, G6 worst 0.016, G5 merge
3.3e-5 (argmax 2048/2048), held expert change 0.0, resume identity PASS, metis-train.sh default identity PASS. The speed
table is from the split-K binary (011ebf8), whose hot path the final guards do not touch (compile-time dead branches).
run-tests.sh (fa375f5, under gpu-wait, `.work/st/run/rt1.log`): rc=1, FAIL 3291 / 3297. The 6 failures are all
test_text (serve/front): the shared `.work/ailab` packs kq / bos / nochat have a tokenizer-meta.json whose sha differs
from `exchange/receipts/front/text-oracle.jsonl`, and the sidecar names another gguf. This lane changes no file under
serve/ or tools/; the merge waits for the boss's call on that receipt.
Toolscript: preset
`gpu-queue` (detached <= 300 s gpu-wait job, refuses inline loops/variables) replaces a ~250-character hand-typed line
typed about ten times this lane; it also blocks the re-shelled-variable mistake logged in docs/rules.md.
