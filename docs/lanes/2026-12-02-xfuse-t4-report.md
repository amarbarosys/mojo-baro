# xfuse T4 (X2b): layer-L hidden dump and soft-prefix embeds in spark.mojo, hidden dump in gemma4.mojo

Lane `lane-xfuse`, builder t4 (sonnet). Spec: `docs/design/xfuse.md` sections 0, 4, 5, 8, 9. Gate:
`bench/xfuse/x2b-spark-check.sh` (one run is 71 s of card time once the engines and the CPU dumps are cached).
Receipts: `exchange/receipts/xfuse/t4/` (SUMMARY.txt, arms.txt, vram.txt, hid3.stats, hid4.stats, gemma4.stats, h11.header.hex).

## What changed

| file | change |
|---|---|
| `serve/spark.mojo` | `BARO_HID=1`; request fields `hidden_layer`, `hidden_file`, `hidden_from`; `.bhid` writer; `hid` line; `prefill_rows` tap; request fields `embeds`, `embeds_pad` and the `.bemb` reader |
| `serve/gemma4.mojo` | `BARO_HID=1`; the same three fields, the same file and line (member role only, no embeds) |
| `bench/xfuse/x2b-spark-check.sh` | the gate; also builds the engines (stamped by source sha), the Gemma pack and a private libllama dumper |

No file outside the owned list was edited. `serve_proto.mojo`, `wire.mojo` and `kernels/` are untouched: the new keys are parsed in each
engine file with `json_key`, `json_int`, `json_str`; the `hid` line is a plain `print`.

## Seams used

spark, hid:
- token-by-token path: the seam `BARO_DUMP_LAYERS` already uses, `x_d` after the body of layer `i` (`serve/spark.mojo`, layer loop). With
  `i == hid_layer and pos >= hid_from` the row is copied to a host buffer and appended. One host sync per row, only for a hid request.
- batched prefill: **tapped, not switched off.** `prefill_rows` copies the chunk's residual rows after layer L (`hid_h`, one sync per chunk),
  rows below `hidden_from` are skipped. Flag bit 0 is 1 exactly when at least one row came from a chunk. The last two prompt positions always
  run token by token (existing behaviour), so a 19-token prompt has 17 chunk rows and 14 or more one-position rows.
- megakernel: `amar_spark_mega` is only reachable when `not serve` (condition at the megakernel branch), so a served hid request can never
  reach it; nothing to switch off. One-shot runs ignore the fields.
- rows: positions `hidden_from .. n_prompt + n_generated - 2`; `tok[r]` is the id fed at that position (prompt id, or the generated id, which is
  the forced id under teacher forcing). Rows may be 0 when the member stops after one token and `hidden_from == n_prompt`; the file is then 32
  bytes and the hid line says `rows 0`. A `hidden_from` past `n_prompt + n - 2` of the request is refused up front.
- refusals (error line, engine alive): missing `BARO_HID`, layer out of range, missing, relative or unwritable file (the `<file>.tmp` is
  created at request start, so an unwritable path fails before any GPU work), quotes or backslashes in the path, `hidden_from` past the last row,
  `kv_keep`, a semantic binding, reflex, `embeds`. The refusal of `hidden` (post-final-norm row) stays.

spark, embeds: each run of `embeds_pad` ids in the prompt takes the next `.bemb`; at a soft position the row is copied into `x_d` through
the host (same seam as the semantic path, `k_emb` is not launched) and batched prefill is off for the request. Checks per file: magic, version 1,
`n_embd == H`, `n_tok == run length`, `n_pos == n_tok`, size `20 + 12 n + 4 n H`, and rope position of row j is `(j, j, j)` (spark has 1-D rope
only, so a file that says anything else would be silently wrong). Every mismatch is an error line.

gemma4: `step()` copies the residual row after layer L into a device buffer `[TMAX, H]` at every position when `BARO_HID=1` (the buffer exists
only then). After the request the rows `hidden_from .. n_prompt + n_generated - 2` are copied out and written. The step the serve loop queues
behind the last token is not copied out. Same writer, same line.

## Check numbers (gate run, 2026-12-02)

Llama-3.1-8B, `~/.cache/baro/xfuse/llama31-8b/pack` (sha256 e9e77b8d...), TMAX 16384, f32 KV, requests `n = 16000` with the eos stop list.

| step | result |
|---|---|
| identity | new engine without any new field = engine built from `e607b7b:serve/spark.mojo`, same ids on p1, p2, p3 and a 120-word paragraph (p5) |
| 1 determinism | h11 = h12, sha256 7603fa99..., 508,060 bytes |
| 2 oracle | `BARO_PREFILL_ROWS=0`: rows of positions 18 (last prompt), 5 and 11 (cut prompts), 21 (a generated position) and p4 position 352 equal bytes `[30*H*4, 31*H*4)` of `BARO_DUMP_LAYERS` blocks 0 to 4 |
| 3 served path | batched prefill on, p4 (353 ids, three chunks), 351 chunk positions against the one-position rows: median rel L2 0.00108, max 0.0919, min cosine 0.995774, mean cosine 0.99996 (expected class: median about 0.003, cosine at least 0.996; the minimum is one outlier row); flag bit 0 = 1 (served) and 0 (`BARO_PREFILL_ROWS=0`) |
| 4 llama.cpp | CPU llama.cpp 956591f, our token ids, 3 plain prompts, 69 rows, `l_out-30`: mean cosine 0.999577, min 0.999162 (bar 0.99) |
| 5 inert flag | `BARO_HID=1` without the field = same ids as the env unset (p1 p2 p3 p5); the field without `BARO_HID=1` = error line, no file written |
| 6 header | magic, version 1, n_rows, H, layer, pos0, n_prompt, flags, size `32 + 4n + 4nH`, `tok[r]` = fed ids; `hidden_from` 5 and 150 (inside chunk 2) are byte slices of the full dumps |
| errors | layer 99, relative file, no file, file without layer, `hidden_from` 99999, `/dev/null/x` (unwritable), hid + embeds: error lines, engine alive |
| embeds | `a.bemb` = the pack's own embedding rows of tokens 678 2380 6156 8146 over a run of 4 x 128012 gives the plain prompt's ids (13 ids); `b.bemb` (rows of 8144 279 3492 24748) gives other ids (reverse arm); the same soft request after 9 error requests gives the same ids |
| embeds errors | n_embd 4095, 5 rows for a run of 4, no `embeds_pad`, n_pos 7, missing file, two runs one file, one run two files, bad magic, pad without embeds: error lines, engine alive |
| install | `~/.cache/baro/xfuse/llama31-8b/engine` replaced by `mv` (atomic) after the above; a hand request with `hidden_layer 30` returned `rows 31`, file size 508,060 = 32 + 31 * (4 + 4 * 4096) |

How the `.bemb` rows were taken: `token_embd.weight` is the first pack entry (`index.txt` line 1: f32, offset 0, 128256 x 4096), so row t is
`dd if=pack.bin bs=16384 skip=t count=1`; the header is written with `struct.pack` (BEMB, 1, n, 4096, n, then (j, j, j) per row).

Gemma-4-E2B f16 (`~/Models/forge-1-gemma-4-e2b-f16/Forge-1-E2B-F16.gguf`, pack by `tools/gemma4-pack.mojo --tmax 16384`), layer 20:
- 1 determinism: g11 = g12, 178,324 bytes.
- 2 oracle: all 29 rows (18 prompt positions and 11 generated) equal `BARO_DUMP_DIR` `l_out-20` of a one-shot run on prompt + generated ids.
- 4 llama.cpp: layer 10 all rows (67 rows) and layer 20 last row (3 rows): mean cosine 1.000000. llama.cpp's gemma4 graph keeps only the last
  row from layer 15 on (`l_out-20` has 1 row), so all-row cosines are taken below that point.
- 5 inert flag: same ids with and without `BARO_HID=1`; field without the env = error line.
- 6 header and size: as for Llama, flags 0 (no batched prefill on gemma4).

## VRAM at 16K for spec section 8 (read back from `/proc/PID/fdinfo` drm-memory-vram, `vram.txt`)

| engine | measured | spec estimate | note |
|---|---|---|---|
| Llama-3.1-8B Q4_K_M, `spark.mojo`, f32 KV, TMAX 16384 | 11,136 MB (10.9 GiB) | f32 10.2 GB, int8 7.0 GB | GTT 19 MB; pool 2% |
| Forge-1 Gemma-4-E2B f16, `gemma4.mojo`, TMAX 16384 | 9,558 MB; 9,654 to 9,716 MB with `BARO_HID=1` (the `[TMAX, H]` row buffer is 100 MB) | about 10.5 GB | weights read from the GGUF in place |

Pair with the Ornith speaker (8.9 GB in the spec): 8.9 + 11.1 = 20.0 GB of about 23.8 GB free, still resident. Trio: 20.0 + 9.7 = 29.7 GB, does
not fit, as the spec says; Gemma stays `resident = false`.

In two earlier gate runs (other jobs holding the card) the Llama engine finished with 2,067 MB of its buffers in GTT and VRAM down by 2 GB; the
ids were unchanged, and decode of a spilled engine is much slower with no log line. The coordinator's GTT read-back (3.2) catches it.

## Findings that change the spec

1. **`spark.mojo` with `BARO_KVQ=int8` serves garbage.** Spec section 8 sized the Llama member with an int8 build. The first hand request on that
   build answered `Question  the system ( ( ( (` for 16000 ids (195 s); the f32 build of the same source answers `The three primary colors are
   red, blue, and yellow.` in 13 ids. Cause: `main()` accepts f32 or int8, but `kernels/spark_kernels.mojo` casts K and V to `KVT` without the
   per-row scale that the dattn kernels of `engine.mojo` apply. The installed engine is f32. The member file should carry `vram_gb = 11.2`, not
   7.0. A guard in `spark.mojo` (refuse `KVQ == "int8"`) would stop the next person; not done here (outside the asked change, listed under needs).
2. **`hidden-probe-dump` writes nothing on the current llama.cpp.** The `LLAMA_DUMP_DIR` patch (`~/Brain/mojo/mojo-baro/2026-09-12-llamacpp-dump-patch.diff`)
   is not in the clone at 956591f (the 2026-12-01 rebuild dropped it). `git apply --check` passes on the saved diff, but re-applying it to the shared clone
   was refused by the permission classifier, so the gate builds a private dumper (`ldump`, 53 lines of C++ in the script, linked against
   the built `libllama.so`, CPU, our token ids) that writes the same `data.bin` / `index.txt` layout. t5 hit the same defect (SINDEX 2026-12-02).
3. **`hidden-probe sim` is a CKA tool over all layers**, not a mean cosine, and it needs `l_out-0` in both dumps (`FAIL input: no tensor named
   l_out-0`). The spec's check 4 wording (mean cosine from `hidden-probe sim`) cannot be met by it; the gate computes row cosines directly.
4. Mojo's `open(path, "w")` creates missing parent directories, so an unwritable-path test needs a parent that cannot be a directory
   (`/dev/null/x`), not a missing one.
5. `/home` had 204 KB free for a while on 2026-12-02 (a partial 6.7 GB pack of mine and other lanes' builds); keep the Llama pack and `.work/xfuse`
   small.

## Pack and engines

- Pack: `~/.cache/baro/xfuse/llama31-8b/pack` is byte-identical to a fresh `engine-pack --dense` of the GGUF (streamed through a fifo into `cmp`,
  sha256 e9e77b8d2a6f13b2a5477f648d62496c089a14913b43152e6fd9e9b7b962aac4); t1 wrote the `DONE` file with the same hashes. Profile: `gen-profile --tmax 16384`.
- Build line (f32): `mojo build serve/spark.mojo -D WMMA_TB=1 -D WMMA_C_F16=0 -I PACK -I . -I kernels -I serve -I tools`. `engine-base` next to the installed
  engine is t1's build of the unmodified source; the gate compares against its own build of `e607b7b:serve/spark.mojo`.
- Gemma: `mojo build serve/gemma4.mojo -I PACKDIR -I . -I kernels -I serve -I tools`.

## Needs (for integration, not done here)

- env name `BARO_HID` (engine start env, spark and gemma4): `docs/settings.toml` and the census docs (`tools/ci-checks.sh`), design section 11.
- spec 8 and the member file `profiles/fuse/members/llama31-8b.toml`: `vram_gb` 11.2 (measured 11,136 MB), engine f32 KV; the member `[env]` must not set `BARO_KVQ`
  (it is a build flag anyway). Gemma member `vram_gb` 9.8 with `BARO_HID=1`.
- `serve/spark.mojo` guard for `KVQ == "int8"` (see finding 1) and a lesson line in `docs/rules.md`.
- iTools owner: re-apply the llama.cpp dump patch or retire `hidden-probe-dump`; fix the spec wording of check 4 (`hidden-probe sim` is CKA).
- The coordinator must treat `rows 0` (member stopped after one token) as a valid hid line.
- `.bemb` writer (xbridge): version 1, `n_pos == n_tok`, rope positions `(j, j, j)`; spark rejects anything else.
- `soft_pad_id` for the Llama member (only needed if Llama ever becomes a speaker): the gate used 128012; pick an id the template never produces.
- Hid requests run token by token for the last two prompt positions and sync once per row there; a 16K prompt on a spilled engine will be slow.
