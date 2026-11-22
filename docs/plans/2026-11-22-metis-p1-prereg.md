# Metis P1: continued pretraining on 1.1B fresh tokens, prereg (2026-11-22, frozen before the first update)

Part of docs/plans/2026-11-22-metis-overnight.md. Fallback line: AR Metis, same shape (72,632,320 params).

## Fixed
- Start: `.work/mx/run/m/params.f32` (x4096, 2026-11-21 06:25) via `init=`; fresh AdamW state.
- Corpus `.work/ov/p1.u16` = 1,238,570,579 ids: fresh wiki6g bytes [1,545,431,235, ...) never trained (first 9 of 16
  line-aligned parts, ~615M ids) then gold 625,394,726 ids (coios-brain leads: papers, arXiv, code, docs; Brain notes;
  wiki formulas; transcript user/assistant text), dedup by hash, gitleaks + pattern scrub (150 lines redacted, 0 key
  patterns left), Mario's email replaced. x4096 tokenizer (bpeq encode, sha 36fbde8c).
- Tool rows every update: `ecorp=.work/ov/tools.u16` (proto2 tool/math mix + app rows with app names, 55.4M ids) `emix=0.1 emixall=1`.
- lr 1e-4 (restart rule: 3e-4 raised bpb 2.1%), warmup 30, WSD cool 0.2, 67,140 updates x 16,384 ids = 1.1B ids, S4096
  (q4096k1), seed 1, chunks of ~10 min, resumed byte-identically.
- Parameters read back from train.log args line before the first chunk counts (init, ecorp, emix, lr).

## Predictions (frozen)
1. llama-perplexity on `.work/proto2-gate/tail.txt` (the same file as the x4096 gate, 28.17) <= 26.5.
2. toolgate used >= 50/56 (no drop) and runaway max_per_msg reported.
3. App check (app tool names) valid calls >= 4/8 (start 0-1/8).
4. ARC-E >= 0.315, LAMBADA acc >= 0.108 (no drop vs start).
5. Trainer test_bpb reported (new tail = gold, not comparable to 1.2951).
No kill line; a miss means find the limiter.

## Amendment 1 (02:3x, before any update: chunk 1 failed at arg parse, 0 updates)
q4096k1 (kernel lane) predates `emixall` (FAIL arg). P1 runs on `.work/sleep/bin/q2048s` (main build, used by every sleep
arm with emixall) at S2048 b8 (16,384 ids per update, 142 ms steady), chunks of 4200 updates. Bars unchanged.

## Results (2026-11-22 06:2x; 67,140 updates done 06:05, 141 ms/update; 4 relaunches between chunks, resumes byte-identical)
| # | prediction | bar | result | verdict |
|---|---|---|---|---|
| 1 | llama-perplexity tail.txt | <= 26.5 | not run; substitute: gate test_bpb on the x4096 test set **1.2330** vs 1.2951 (-4.8%) | NOT RUN (substitute better) |
| 2 | toolgate | >= 50/56 | **55/56**, runaway max_per_msg **1** (start 223); dev gate 9/16 (start 15/16: regression) | PASS (dev regressed) |
| 3 | app check, app names, valid | >= 4/8 | valid 8/8, right 7/8, **final 7/8** (start 0/8) | PASS |
| 4 | ARC-E >= 0.315, LAMBADA >= 0.108 | | ARC-E 0.3152, LAMBADA 0.1281 (ppl/tok 19.85 vs 21.50); ARC-C 0.184 (0.166), PIQA 0.535 (0.542) | PASS (PIQA -0.7 pt) |
| 5 | trainer test_bpb (new tail) | report | 1.7737 after chunk 1 -> 1.6454 final | reported |
