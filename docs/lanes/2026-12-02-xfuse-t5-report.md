# xfuse t5 report: bridge trainer, xbridge tool, smoke, frozen X5 protocol (2026-12-02)

Lane `lane-xfuse`, builder t5 (sonnet). Spec `docs/design/xfuse.md` (e607b7b). Skills loaded: mojo-baro, latent, training,
mojo-dev, gpu-kernels, bench-gates, lanes. Thinking state: no model generated text in this task (the trainer sees
hidden rows only); the X5 protocol fixes thinking ON for every arm.

## Commits, in the required order

| order | commit | what |
|---|---|---|
| 1 | 06fca13 | `bench/xfuse/x5-protocol.md`: the frozen X5 protocol, before any code and any run |
| 2 | e68a731 | `miniagi/xfuse/PREDICTIONS-smoke.md`: the four predictions of spec 6.9 plus four extra ranges, before the first GPU run |
| 3 | 0ab6660 | trainer, xbridge, xalign (+ test), xkern, xdata, xdump, oracle |
| 3 | 61c9334 | checks.sh, own-process VRAM read-back, step-0 train loss, receipts of the non-smoke stages |
| 3 | (this commit) | README, smoke receipt, this report |

`git log --oneline -- bench/xfuse/x5-protocol.md miniagi/xfuse/PREDICTIONS-smoke.md` shows both ahead of the first smoke receipt
(`exchange/receipts/xfuse/t5/smoke.txt`, written at the smoke job after 61c9334).

## Done checks

| check | command | result |
|---|---|---|
| xalign hand cases | `.work/xfuse/t5/bin/test_xalign` | PASS 9/9 (equal splits, one speaker token over three member tokens, two speaker tokens in one member token, boundary, straddle tie to later row, different totals, zero-length BOS row, finer member rows, empty list refused) |
| gradient oracle | `bash miniagi/xfuse/checks.sh tiny-oracle` | gm 4.0e-7, wp 3.8e-7, w1 5.3e-7, w3 5.1e-7, w2 4.5e-7, g 3.9e-8, ce 1.4e-9, cos 1.6e-7: all at most 1e-4; the gate fails at tolerance 1e-9 (9 flagged) |
| gate 0 | `checks.sh gate0` and the smoke job | byte-equal on the tiny set (f32 GEMM, 1024 of 1024 elements) and on the smoke set (bf16 path, 2,097,152 of 2,097,152) |
| rerun | `checks.sh rerun` | same seed: step-40 sha256 equal; another seed and `shuffle=1` differ |
| resume | `checks.sh resume` | resume at step 20 of 60: step-60.xbr equal, step-40 moments equal |
| data | `checks.sh data` | 80 GSM8K items, llama.cpp ids equal our tokenizer ids on 80 of 80, 6818 rows (5697 train, 1121 val), one train and one val pair printed beside each other in the receipt |
| smoke | `gpu-wait run --shared --vram 8 --mem 16 --timeout 1200 -- bash -c "cd ... && bash miniagi/xfuse/checks.sh smoke"` | exit 0, "smoke PASS (every prediction met)"; the brief's command lacks `--mem`, which the queue now refuses |
| xbridge as a user | `xbridge apply smoke/matched/step-300.xbr p0.bhid p0.spans ONE.bemb`, `xbridge info ONE.bemb` | `{"rows":36,"n_embd":4096,"ms":177.3,"bridge_sha":"36c2c160..."}`; `bemb n_tok 36 n_embd 4096 n_pos 36 size 590276 expected 590276 OK` (590276 = 20 + 12*36 + 4*36*4096) |

## Smoke: predictions, each with its numbers

State before queueing: 29,364,225 parameters, 6818 rows, batch 512, 300 steps, four runs, about 8 GPU-minutes estimated
(measured: 4 x 49 s of runs plus loads), card VRAM 1.1 GB used of 24 GB, `gpu-wait list` printed before and after (in the receipt).

| prediction | result | numbers |
|---|---|---|
| (e) step-0 val CE in [11.5, 14.0] | MET | 12.453 (ln 248320 = 12.42) |
| (a) val CE falls at least 1.0 nat, val top-1 above the most frequent target share | MET | 12.453 -> 2.585 (9.87 nat); top-1 0.6646 against 0.1213 (token 220, the space) |
| (b) `shuffle=1` val CE at step 300 at least 1.0 nat above matched | MET | 7.120 against 2.585 (+4.53 nat) |
| (c) same-seed rerun and resume at step 100 byte-identical | MET | step-300.xbr sha256 `36c2c1600e00c485a722f1c7a30e1846f16c629467f54bb9e3844cbe18361ee0` for all three; gate 0 byte-equal |
| (d) oracle bar 1e-4 | MET | worst tensor 5.3e-7 |
| (f) train CE falls at least 3.0 nat | MET | 12.447 -> 0.252 |
| (g) `sep` above 0.5 matched, within 0.5 of 0 shuffled | MET | 8.907 and 0.148 |
| (h) process VRAM under 8 GB | MET | 5121 MB (own process, fdinfo); card peak 6.3 to 6.9 GB with other jobs |

Reading: matched val top-1 0.66 and val cosine 0.648 against train CE 0.25 show a large train/val gap (64 items, 5697 rows
for 29 M parameters), as expected. `sep` 8.9 says the trained map uses its input: val CE with another item's rows is 8.9 nat worse.
The shuffled-sender run learns the marginal token distribution (val CE 7.12, cosine 0.29, top-1 0.081 which is under the
frequent-token share) and nothing else. The smoke proves the trainer, not the bridge: 300 steps on 64 items is far under the
budget of a real run, the rows are `src=llamacpp` (CPU), and v1 has no gradient through the speaker (spec D7).

## Numbers

| item | value |
|---|---|
| model | hm 4096, hs 4096, r 1024, np 29,364,225 (4096 + 4096^2 + 3*4096*1024 + 1) |
| step time | 142 to 146 ms at b 512 (3.5 to 3.6 k rows/s), 300 steps in 43 to 44 s; per step: three bf16-operand GEMMs of 0.5 TFLOP and 1.0 TFLOP for the table, the two table GEMMs dominate |
| peak VRAM | 5121 MB own process (4.07 GB f32 unit table + 0.51 GB logits + 0.47 GB params and moments); card total 6.3 to 6.9 GB |
| peak RSS | 1.8 GB (2.2 GB for the resumed run, which reads the moments) |
| xbridge apply | 36 rows: 165 to 216 ms (read 117 MB bridge, align, 4096 x 4096 + 3 x 4096 x 1024 MACs per row, write), 16 cores, other jobs running; about 4.6 to 6 ms per row at this length; sha256 of the 117 MB bridge adds about 0.4 s (`xbridge info`: 0.8 s with the file read) |
| table | 248320 x 4096 bf16 from `pack.bin` offset 0, `nu` = 0.881729483604 (median row norm), stored in the `.xbr` header |
| llama.cpp rows | `xdump` 80 prompts, 5.9 s for the first (model load included), all 80 under 6.5 min in the data stage together with the tokenizer and pairs |

## Decisions and deviations from the brief

- `hidden-probe-dump` does not dump on the current llama.cpp build (no LLAMA_DUMP_DIR patch in 956591f; confirmed by hand on one prompt). The smoke rows come from `miniagi/xfuse/xdump.cpp`, which reads the same `l_out-30` tensor through libllama `cb_eval` and writes `.bhid` directly (row 0 is BOS, row count equals the token count, ids equal ours). The spec's private "turn a dump layer into a .bhid" helper exists too (`xbridge dump2bhid`) but is not used by the smoke.
- The oracle bar of 1e-4 is held with the exact f32 GEMM (`f32=1`), as spec 6.8 words it. The real path rounds GEMM operands to bf16 (lops `Gemm`); the gradient of that path against the f32 path is UNVERIFIED (not measured here). Gate 0 and the smoke ran on the bf16 path.
- `xbridge apply` cannot refuse a wrong member id: the `.bhid` (spec 4.3) carries none. It refuses `layer`, `hm`, sizes and a spans count that differs from the rows.
- `items.tsv` column 4 is the sha256 of the speaker-ids file (the text itself is not stored).
- Receipts are under `exchange/receipts/xfuse/t5/` and were `git add -f`: `exchange/` is ignored.
- Step-0 evaluation, the train CE at step 0 and the `own_vram` read-back were added to `xfuse` beyond the spec log line.

## Bugs found on the way

- Use after free: `f32_view(raw, 0)` and `unit.unsafe_ptr()` passed to the upload after the List's last use. The first row of the speaker table read zeros, the oracle sat at 1.7e-4 and the same check printed two different losses. Found by running the check twice and by per-column log ratios of the softmax; fixed with later uses; the same pattern was removed from `xbridge` (`rows`, `apply`, `fwd`, `pairs`). Lesson in `~/Brain/SINDEX/mojo-baro.md`.
- The VRAM base read from `mem_info_vram_used` was stale (a process still releasing 6 GB): replaced by the own-process read.

## Open items

- X5 point predictions and the freeze block (protocol section 12) wait for the real bridge (X4) and the val pilot.
- `bench/xfuse/x5-gate.sh` (the gate script that implements the protocol) is in nobody's file list.
- The bridge in these receipts is a smoke bridge (`src=llamacpp`); a served bridge is trained on engine dumps (`src=engine`).
- CPU `xbridge fwd` against the GPU forward on the same rows: not compared (UNVERIFIED); the rows path of `apply` and the trainer share the model definition and the oracle covers the trainer.

## needs (for integration and other owners)

- `tools/ci-checks.sh`: rows for `miniagi/xfuse/{xio,xalign,xkern,xfuse,xbridge,xdata}.mojo`, `test_xalign.mojo`, `xdump.cpp`, `checks.sh`, `tools/xfuse_oracle.py`; build lines are in `miniagi/xfuse/README.md` and `checks.sh build` (`xbridge` and `xdata` need `-I serve`, `xdata` also `-I .`).
- Env names of `checks.sh` (not engine env): `ORACLE_PY`, `MOJO`, `LLAMA_GGUF`, `ORN_GGUF`, `PACK`, `LLAMA_CPP`, `XFUSE_CACHE`. No new env name read by an engine.
- `docs/rules.md` (not owned): "a raw pointer into a List does not keep it alive; the last use of the List is taking the pointer" and "hidden-probe-dump dumps nothing on llama.cpp 956591f".
- iTools owner: `hidden-probe-dump` is broken on the current build (restore the patch or point it at `xdump`).
- `serve/PROTOCOL.md` / coordinator (t1): `BARO_XBRIDGE` is `.work/xfuse/t5/bin/xbridge` (or an installed copy); `apply` prints one JSON line and its `bridge_sha` costs a sha256 of the 117 MB file each call (cache it per `.xbr` if serve latency matters).
- Memory index entry for `MEMORY.md` is the integrator's (not written here).
