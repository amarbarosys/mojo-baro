# miniagi/xfuse: the cross-family bridge trainer (X3)

Trains a row-wise translator from a member model's layer-L hidden rows to the speaker's input-embedding space, and
applies it on the CPU. Contract: `docs/design/xfuse.md` (6.2 to 6.9). Gate protocol: `bench/xfuse/x5-protocol.md`.
Smoke predictions (frozen before the first run): `PREDICTIONS-smoke.md`. Oracle: `tools/xfuse_oracle.py`.

| file | role |
|---|---|
| `xkern.mojo` | GPU kernels (no comments): bf16 table row-normalise, unit-norm fwd/bwd, cosine term, gate mix and scale, gate dot |
| `xfuse.mojo` | trainer: `train`, `check`, `gate0`, `nu` (GPU); reuses `Gemm`, `adamw_k`, `sumsq_k`, `clip_k` (lops), `rmsn_fwd_k`, `ce_big_k`, `coldot_k` (bkern), `swiglu_*` (ops) |
| `xbridge.mojo` | CPU tool: `apply`, `pairs`, `control`, `info`, plus helpers `fwd` and `dump2bhid` (no GPU context) |
| `xalign.mojo`, `test_xalign.mojo` | the one C2C string-coverage alignment (exact Int overlaps, ties to the later row) and its 9 hand cases |
| `xio.mojo` | `.bhid`, `.bemb`, `.xbr`, spans readers and writers, sha256 (`serve/sha256.mojo`), speaker-pack table index |
| `xdata.mojo` | smoke-data helper: GSM8K texts, both tokenizers' prefix-decode spans, `show`, `freq` |
| `xdump.cpp` | layer rows through libllama `cb_eval`, written as `.bhid` (src=llamacpp) |
| `checks.sh` | stages build, tiny, tiny-oracle, gate0, rerun, resume, data, smoke; receipts `exchange/receipts/xfuse/t5/<stage>.txt` |

## Build

```
mojo build miniagi/xfuse/xfuse.mojo   -I miniagi/xfuse -I miniagi/bridge -I miniagi/latent -I miniagi/train -I serve -o .work/xfuse/t5/bin/xfuse
mojo build miniagi/xfuse/xbridge.mojo -I miniagi/xfuse -I serve -o .work/xfuse/t5/bin/xbridge          # the coordinator's $BARO_XBRIDGE
mojo build miniagi/xfuse/xdata.mojo   -I miniagi/xfuse -I serve -I . -o .work/xfuse/t5/bin/xdata
g++ -O2 -std=c++17 miniagi/xfuse/xdump.cpp -I $L/include -I $L/ggml/include -L $L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o .work/xfuse/t5/bin/xdump
bash miniagi/xfuse/checks.sh build        # all of the above plus the xalign test
```

`xbridge` and `xdata` need `-I serve` (sha256, tokenizer); `xdata` also `-I .` (uregex). `xfuse` always runs under
`gpu-wait run --shared --vram N --mem M --timeout S -- ...` with env inside the command.

## Model and loss (spec 6.2, 6.3)

```
m  = x / rms(x) * gm                       rms over hm, eps 1e-6
y  = m wp + tanh(g) * ((silu(m w1) * (m w3)) w2)
yh = y / max(|y|, 1e-6)                    out = nu * yh at serve time (xbridge)
loss = CE(yh Eh^T / tau, s) + lam (1 - yh . Eh[s])      mean over the batch rows, tau 0.05, lam 1
```

`Eh` = `token_embd.weight` of the speaker pack (bf16, offset and shape from the pack `index.txt` and `tokenizer-meta.json`),
unit rows, loaded once (4.07 GB f32 on the card for Ornith); `nu` = median row norm of the raw table (0.8817 for Ornith),
stored in the `.xbr` header (12 decimals). Init: `gm` 1, `wp w1 w3` N(0, 1/hm), `w2` N(0, 1/r), `g` = ginit (1.0).
GEMMs round both operands to bf16 and accumulate in f32 (lops `Gemm`); `f32=1` swaps in the exact f32 GEMM of `ops`
(used by the tiny oracle check). Weight decay on `wp w1 w3 w2` only (the contiguous middle of the parameter vector).

## Flags

```
xfuse train data=DIR out=DIR [steps=300 b=512 seed=1 lr=3e-4 warmup=30 wd=0.01 clip=1 r=1024 ginit=1.0 lam=1.0 tau=0.05
            every=25 ckpt=100 shuffle=0 resume=PATH items=N f32=0]
xfuse check data=DIR case=DIR [b= r= seed= ginit= lam= tau= shuffle= items=]   params.f32 grad.f32 batch.txt + act-*.f32 of step 0, exit
xfuse gate0 data=DIR [b= r= seed= f32=]    g = 0: the output equals the linear path byte for byte
xfuse nu data=DIR                          print the table's median row norm
```

AdamW (0.9, 0.999, 1e-8), fp32 master weights and moments, global-norm clip, linear warmup then cosine to 0 at `steps`.
The batch of step t is `mix(seed, t, k) mod n_train_rows` (with replacement): a pure function of seed and step, so
`resume=PATH/step-N.opt` (with `step-N.xbr` beside it) continues byte-identically. `shuffle=1` reads each train row's
member vector from the same position of a deranged other item (a fixed derangement by seed); targets stay.
`sep` = val CE with the next item's rows minus matched. NaN in loss or gradient norm: `FAIL nan: step N`, exit 1.
Checkpoints `step-N.xbr` (every `ckpt` steps and at the end) and `step-N.opt` are written before any buffer is freed.

Log line: `step N lr .. train_loss train_ce train_top1 val_loss val_ce val_top1 val_cos sep tanh_g gnorm clip ms_step`
(step 0 is the untrained evaluation). `RESULT` line: ms/step, rows/s, peak VRAM of this process (from
`/proc/self/fdinfo`, `vram_own_peak_MB`) and of the card, peak RSS.

## Formats

- Dataset dir (spec 6.6): `meta.txt` (`hm hs vocab layer member speaker src n speaker_pack speaker_pack_sha member_pack_sha nu`;
  a tiny set uses `embd_f32=PATH` in place of `speaker_pack`), `rows.f32`, `tgt.i32`, `item.i32`, `items.tsv`
  (`item_id split n_rows sha256 of the speaker-ids file`, rows of an item are contiguous).
- `.xbr` (spec 6.7): one header line `baro-xbridge v1 step= seed= hm= hs= r= layer= nu= tau= loss=align member= speaker= src=
  member_pack_sha= speaker_pack_sha= np= order=gm wp w1 w3 w2 g`, then `np` f32. `xbridge info` prints the header and sha256.
- `.opt`: `baro-xfuse-opt v1 step= seed= np=` then the first and second moments, `np` f32 each.
- `.bhid` and `.bemb` as spec 4.3 and 5; `xbridge apply` writes `(t,x,y) = (j,j,j)` and `n_pos = n_tok`.
- Spans file and alignment: spec 6.4. The `.bhid` carries no member id, so `xbridge apply` refuses on `layer` and `hm`
  (and spans count, and file sizes) but cannot check the member id: the coordinator pairs bridge and member by preset.

## xbridge

```
xbridge apply   BRIDGE.xbr IN.bhid SPANS OUT.bemb [max_rows=N]    {"rows","n_embd","ms","bridge_sha"}   (ms: read, align, compute, write; sha256 apart)
xbridge pairs   IN.bhid SPANS SPEAKER_IDS.txt DATA_DIR ITEM_ID SPLIT
xbridge control KIND SEED N_TOK NU SPEAKER_PACK OUT.bemb          KIND = random | filler (filler = the speaker's token for one space)
xbridge info    FILE                                              .xbr (header + sha256), .bhid, .bemb (size check, exit 1 on mismatch)
xbridge fwd     BRIDGE.xbr ROWS.f32 N OUT.f32                     bridge output of N raw member rows
xbridge dump2bhid DUMP_DIR LAYER OCC IDS.txt OUT.bhid             hidden-probe-dump occurrence to .bhid
```

`apply` runs column-block SIMD GEMMs over 16-row tiles, parallel over blocks (`max.algorithm.parallelize`); hs and r must be
multiples of 128. `max_rows=N` keeps the last N output rows.

## Checks

`bash miniagi/xfuse/checks.sh build`, then (GPU stages inside one `gpu-wait run --shared --vram 8 --mem 16 --timeout 1200 -- bash ...`)
`tiny`, `tiny-oracle` (CPU), `gate0`, `rerun`, `resume`, `data` (CPU, about 6 min), `smoke` (about 8 GPU-minutes).

1. gradient oracle: tiny config, f32 GEMMs, torch float64 recompute, every tensor and both loss terms inside rel 1e-4
   (measured 4e-7 to 5e-7); the gate is shown to fail at 1e-9.
2. gate 0: with g = 0 the output equals the linear path byte for byte (tiny f32, smoke set bf16 path).
3. rerun: two same-seed runs byte-identical, another seed and `shuffle=1` differ.
4. resume at step 20 of 60 gives the same `step-60.xbr` and `step-40.opt`.
5. smoke (spec 6.9): predictions of `PREDICTIONS-smoke.md` read off the logs, each printed MET or MISSED with its numbers.
   It proves the trainer, not the bridge.

## Traps found here

- A raw pointer into a `List` does not keep it alive: the list's last use was taking the pointer, the allocator reused
  the block, the first 8 bytes of the speaker table came back zero and the run was nondeterministic. Keep a later use
  (`_ = list[0]`) or pass the list to a function that holds it.
- `hidden-probe-dump` writes nothing on the current llama.cpp build (956591f has no `LLAMA_DUMP_DIR` patch; the tool
  exits "no such file index.txt"). `xdump` takes the same `l_out-L` tensor through `cb_eval`.
- `mem_info_vram_used` includes other jobs and a process that is still releasing: read the own process from fdinfo.
- `exchange/` is ignored: receipts a report cites are `git add -f`.
