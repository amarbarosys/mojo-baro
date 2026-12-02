# lane-easy report (2026-12-02): clone to first token

Plan: `docs/plans/2026-12-02-easy-use.md`. Every row was checked the way a user meets it; the
checks are committed scripts.

## The README quick start did not work for an outsider; now it does

Before: `tools/baro serve PLAIN.gguf` exited 1 (`not a BARO file`). After the fix the server
started, but every chat on a box without `~/iTools/bin/brain-ask` got a `brain_ask` tool
(`BARO_NEURONS=1` default), and a Llama 3 model never stopped (`<|eot_id|>`/`<|eom_id|>` were
missing from the stop list). All three are fixed.

| id | item | check | result |
|---|---|---|---|
| E0 | plain GGUF serve | `bench/plain-serve-check.sh` (Paris + finish=stop) | PASS, Llama-3.2-1B Q4_K_M, 2 tokens |
| E1 | `[1/3] [2/3] [3/3]` stage lines | read in the E0/E8/E9 logs | PASS |
| E2 | `baro` with no args: usage + GGUFs | run | PASS |
| E3 | `baro doctor` | here, bare PATH, inside the container | PASS (0 FAIL; 3 FAIL with fixes when broken) |
| E4 | `baro enable/disable` | `bench/enable-check.sh` | PASS |
| E5 | `--mode fast/long/low-vram` | refusal paths + `bench/plain-serve-check.sh` with `BARO_SERVE_ARGS` | PASS: long on Llama 3.2 1B (log `tmax: 131072`, Paris, stop); low-vram on Qwythos 9B Q4_0 (log `BARO_KVQ: int8`, 16640 B/token, TMAX 32768, stop) |
| E6 | `baro pull` | no-`--yes` path, unknown name | PARTIAL: catalog filled from our own records (4 rows, sha256 pinned; 3 local copies match byte for byte); `pull NAME` finds a local copy by sha256 and fetches nothing; the network download path is still not run |
| E7 | one-screen README + GUIDE.md | settings-check, operate-audit-check | PASS |
| E8 | `bench/fresh-start.sh` | fresh clone, empty cache | PASS, clone to first token 130 s |
| E9 | Containerfile | `bench/container-check.sh` | PASS, image 11.1 GB |
| E10 | `tools/baro-dist.sh` | unpack + install.sh | PASS to uv sync (21 MB tarball) |

Preflight PASS 87b70766a71f (before this report). run-tests on the lane at 95dfb0b: rc=0, FAIL 0, PASS turn-api,
ckpt-s4 PASS after the identity re-pin (pack.bin mtime had changed with the same bytes, so weights_uuid read null).
Receipts: `exchange/receipts/easy/` (run-tests.log tail, e5.log, serve logs).

## Owner steps left

- Publish the E10 tarball as a GitHub release; push the image; AUR package.
- Allow one Hugging Face API read (`MODEL_DL_ALLOW`) to fill `docs/models.tsv` with verified names.

## Numbers

- fresh clone: clone 0 s, uv sync 0 s (warm uv cache), cargo 19 s, cold engine + pack + chat 110 s.
- image: 11.1 GB (ROCm 7.2.4 dev base 1.1 GB; the rest is the MAX venv and the Rust toolchain).
- tarball: 21 MB.
