# Prereg: Metis tool parity, host columns (lane tool-parity, 2026-11-21)

Spark toolgate 0/56 was retrieval, not the template. This prereg freezes the checks that prove the fix, before the
first toolgate run of this lane. Bars come from the brief (`.work/2026-11-21-tool-parity.md`).

## Diagnosis (receipts in `.work/parity/`)
Server log of the 0/56 probe: `neurons: 1187 chars`, then `chat_template render: 1855 chars` for a 562-char minja
render. `tools/baro serve` exports `BARO_NEURONS=1` by default; the Rust front (`serve/src/main.rs` chat_once, not the
Mojo front) appends the retrieved notes to the last user turn. 1855 - 562 = 1293 = 1187 notes + 106 wrapper chars.

## Fix under test
- `miniagi/latent/metis-chat.sh` ENGINE=baro: `BARO_NEURONS=0`; every request body carries `neurons: false`
  (llama-server ignores it). TMAX 32768, so max_tokens 16000 fits a tool conversation (16K floor).
- `serve/src/main.rs`: `POST /apply-template` = llama-server's endpoint plus `tokens`, through the same `render_chat`
  as chat_once.

## Check 1: render parity (deterministic)
`metis-parity.sh render` on the 56 toolgate first-turn requests (+ 8 app cases when w04 delivers them).
- Reverse arm: tools/baro default env (retrieval on), body without `neurons` -> must FAIL.
- Candidate: `BARO_NEURONS=0` -> PASS = prompt bytes equal AND ids equal on N/N.
- Precedence control (agy 4): retrieval-on server, body with `neurons: false` (the harness bytes) -> must PASS.
- Multi-turn (agy 2): after the L8 run, one turn-2 request per row that called a tool: `[system, user, assistant with
  L8's first call, tool with L8's stored result]`, the same JSON to both servers -> PASS = bytes + ids equal N/N.
  The same file is the phone's turn-2 input (`.work/parity/turn2.jsonl`).

## Check 2: toolgate through both servers (greedy, real tools)
Same 56 questions (`.work/tooldata`, `metis-toolgate.sh ... 30 20 10 0`, the B run's selection), same request bytes.

| arm | engine | weights | flags |
|---|---|---|---|
| L8 | llama-server, NGL 99, `-c 32768` | `.work/mx/gate/metis-73m-x4096.q8_0.gguf` Q8_0 | Q8=1, MAXTOK 16000, TEMP 0 |
| L8b | L8 again (same-arm control) | same | same |
| B | `tools/baro serve` (spark) | `.work/spark-mx/metis-73m-x4096.baro.gguf` (pack: 26 q8 matrices, f32 act) | BARO_NEURONS=0, BARO_TMAX 32768, MAXTOK 16000 |
| L | llama-server, NGL 99, `-c 32768` | `.work/mx/gate/metis-73m-x4096.gguf` F32 | Q8=0 (reported: the F32 gate standard) |

The bar reference is L8, not L (agy 1): the baro pack serves q8 matrices, so B vs F32 mixes precision with engine.
Whether baro's q8 rows equal llama's Q8_0 blocks is not known; B vs L8 divergence is not blamed on the engine until
the q8 bytes are compared.
Jobs split js (30) / brain+web (26) to stay under 300 s each; parts are joined in order before scoring.
- `same_calls` = the full call list (name + args, in order) equal between two arms on a row.
- Bar: B vs L8 `same_calls >= 54/56` AND `|used_B - used_L8| <= 1`.
- Healthy reference (codex 1): toolcmp is VOID when the reference arm has used < N/2 (two empty arms agree 56/56).
  L is also compared with the historical B run (50/56 used at ctx 0).
- Control: L8b vs L8 on the same metric. If L8b vs L8 is itself below 54 (web or brain results change between runs),
  the bar cannot judge the engine: report both numbers, name the drifting rows, and replay those rows with stored
  tool results (codex 2, agy 3) before any engine claim.
- Reported, not barred: first_call equal, final answer text equal, B vs L.
- Arm identity: `arms.txt` per arm (server receipt line, model sha256, env).

## Check 3: K2 megakernel in serve decode (only after Check 2 passes)
Read before this prereg: `serve/spark.mojo` gates the megakernel on `sm_on and not serve`, and only below
`att_split_min` (`BARO_ATT_SPLIT_T`, default 128 positions). Serve never runs it; a Metis tool prompt starts at about
80 tokens and grows. Check 3 is therefore UNVERIFIED in this lane unless a serve request shows `spark mega launches >= 1`
(codex 3); wiring it (chunked launches with host stop checks, split attention past 128) is kernel work for a fable lane.

## Partner reviews
codex `2026-11-21-tool-parity-prereg.md.codex.md`, agy `2026-11-21-tool-parity-prereg.agy.md`; both folded in above.

## Freeze manifest
Case file `.work/parity/cases.jsonl` (56 rows, bodies with `neurons: false`) sha256 `5ce59c56c3fceb5f`;
`.work/tooldata` held-out js/brain/web sha256 prefixes `38711aaec851a529` / `4adbebad83d0ab90` / `0bb396cadd9ccc52`.
Runner: `metis-parity.sh tg ARM OUT js|bw`, then `join`, then `toolcmp REF CAND OUT`.

## Deviations
Any change to bars, arms or N after the first run: old value, new value, reason.
1. (after the L8/L8b/L/B runs) llama arms ran at n_ctx_slot 4096, not `-c 32768`: llama-server clamps a slot to
   n_ctx_train (log: `n_ctx_slot = 4096`). baro ran at TMAX 32768, max_tokens 16000. 17 of the 29 B-vs-L8 final-text
   differences are one answer a prefix of the other (a repetition loop cut at 4096 on llama only). Added arm L8x =
   L8 + `--override-kv qwen3.context_length=int:32768` (equal limits). Bar unchanged; reported on L8 (as frozen) and
   on L8x. Parts are resumable (`RESUME=1`) because brain rows outran the 300 s cap.
2. (L8x) row 42 (tg-brain-12, "What do our notes say about board vs reality?") failed 3 times at the 300 s cap: at
   full context llama writes one message with hundreds of brain_ask calls (223 at 4096). It gets a placeholder row in
   L8x, and B vs L8x is judged on the other 55 rows with the same rule scaled: same_calls >= 53/55, used within 1.
3. (19:4x, boss port-collision audit) every toolgate part above ran on the shared default PORT 8795 after 17:40, where
   another lane's llama-server answered health checks (aa5d6d2). All 13 parts are INVALID (`.work/parity/INVALID-8795.txt`);
   render and gen checks bound their own ports (logs show both servers listening) and stay valid. Rerun of L8, B, L8x,
   L8b on PORT 8861 with the busy-port refusal and model read-back on both engines (9ab7029). Stuck-row rule, fixed
   before the rerun: a part whose row count does not grow over 2 tries in a row gets a placeholder for that row, the
   row is listed in `skipped.txt` and left out of every comparison (N shrinks, same_calls >= N-2). L (F32) is not rerun
   (reported-only arm).
