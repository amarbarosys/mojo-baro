#!/usr/bin/env bash
# usage: gpu-wait run --timeout 900 --vram 12 --mem 8 -- bench/fusion/identity.sh OUTDIR
# Phase 2 gate of docs/plans/2026-11-30-fusion-program.md, through baro-serve --parallel (the user path):
#   G1 a 1-member fuse group returns the plain request's text byte for byte
#   G2 two identical members (w .5/.5) return the plain text (log-prob average of equal rows = the row)
#   G3 two members with different prompts return text that differs from member 1 alone (fusion is not inert)
#   G4 every member of a group returns the same text (one draw per step, copied to all)
# Env: ENGINE (.work/engine-fuse8), PACK (~/.cache/baro/ornith-1.5-9b/packs/kq), N (max_tokens, 16000).
# Exit 0 all PASS, 1 any FAIL (FAIL <step>: <reason>).
set -euo pipefail
[ $# -eq 1 ] || { echo "FAIL usage: identity.sh OUTDIR"; exit 1; }
cd "$(dirname "$0")/../.."
out=$1; mkdir -p "$out"
engine=${ENGINE:-.work/engine-fuse8}; pack=${PACK:-$HOME/.cache/baro/ornith-1.5-9b/packs/kq}; n=${N:-16000}
server=serve/target/release/baro-serve; port=18461
[ "$n" -ge 16000 ] || { echo "FAIL floor: max_tokens $n < 16000"; exit 1; }
for f in "$engine" "$pack/identity.json" "$server"; do [ -e "$f" ] || { echo "FAIL arm: missing $f"; exit 1; }; done
pid=""
stop() { [ -z "$pid" ] && return 0; kill -- -"$pid" 2>/dev/null || true; sleep 2; kill -9 -- -"$pid" 2>/dev/null || true; pid=""; }
trap stop EXIT
{ echo "date=$(date -Is) head=$(git rev-parse --short HEAD) dirty=$(git status --porcelain -- serve kernels bench/fusion | wc -l)"
  echo "engine=$engine sha=$(sha256sum "$engine" | cut -c1-16) server_sha=$(sha256sum "$server" | cut -c1-16)"
  echo "pack=$pack $(jq -c '{source, pack_sha256}' "$pack/identity.json" 2>/dev/null | head -c 300)"; } > "$out/arm.txt"
BARO_SPEC=0 setsid "$server" --engine "$engine" --pack "$pack" --port "$port" --parallel 8 --kv-pool 3 \
  --engine-env BARO_TMAX=20480 --engine-env BARO_SPEC=0 > "$out/serve.log" 2>&1 & pid=$!
h=""
for _ in $(seq 600); do h=$(curl -sf "http://127.0.0.1:$port/health" 2>/dev/null || true); [[ $h == *'"ok"'* ]] && break
  kill -0 "$pid" 2>/dev/null || { echo "FAIL start: server died"; tail -20 "$out/serve.log"; exit 1; }; sleep 0.5; done
[[ $h == *'"ok"'* ]] || { echo "FAIL start: no /health in 300 s"; exit 1; }
echo "health=$(jq -c .limits <<<"$h")" >> "$out/arm.txt"
log=$(grep -E "seqs: |BARO_SEQS|BARO_TMAX|BARO_SPEC" "$out/serve.log" || true); head -8 <<<"$log" | sed 's/^/log: /' >> "$out/arm.txt"
[ "$(jq -r .limits.tmax <<<"$h")" -ge 16384 ] || { echo "FAIL arm: tmax below 16384"; exit 1; }
p1="In one short paragraph, explain why the sky is blue."
p2="Answer as a terse physicist in one short paragraph: why is the sky blue?"
ask() {  # name prompt [fuse json fragment]
  local extra=${3:-}
  curl -sf --max-time 900 "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":$(jq -Rn --arg s "$2" '$s')}],\"max_tokens\":$n,\"temperature\":0${extra}}" \
    > "$out/$1.json" || { echo "FAIL request $1"; return 1; }
  jq -r '.choices[0].message.content // .error' "$out/$1.json" > "$out/$1.txt"
}
fail=0
ask plain1 "$p1"; ask plain2 "$p2"
ask g1 "$p1" ',"fuse_group":1,"fuse_k":1'
ask g2a "$p1" ',"fuse_group":2,"fuse_k":2,"fuse_w":0.5' & a=$!; ask g2b "$p1" ',"fuse_group":2,"fuse_k":2,"fuse_w":0.5' & b=$!; wait $a $b
ask g3a "$p1" ',"fuse_group":3,"fuse_k":2,"fuse_w":0.5' & a=$!; ask g3b "$p2" ',"fuse_group":3,"fuse_k":2,"fuse_w":0.5' & b=$!; wait $a $b
[ -s "$out/plain1.txt" ] || { echo "FAIL G0: empty plain text"; exit 1; }
if cmp -s "$out/plain1.txt" "$out/g1.txt"; then echo "PASS G1 one-member group = plain"; else echo "FAIL G1: one-member group differs"; fail=1; fi
if cmp -s "$out/plain1.txt" "$out/g2a.txt"; then echo "PASS G2 two identical members = plain"; else echo "FAIL G2: identical members differ from plain"; fail=1; fi
if ! cmp -s "$out/plain1.txt" "$out/g3a.txt"; then echo "PASS G3 different members change the text"; else echo "FAIL G3: fusion inert (g3 = plain1)"; fail=1; fi
if cmp -s "$out/g2a.txt" "$out/g2b.txt" && cmp -s "$out/g3a.txt" "$out/g3b.txt"; then echo "PASS G4 members share one text"; else echo "FAIL G4: members of a group differ"; fail=1; fi
echo "fuse refusals: $(grep -c 'fuse_group needs' "$out/serve.log" || true)"
wc -c "$out"/*.txt | sed 's/^/bytes: /'
if [ $fail -eq 0 ]; then echo "PASS identity.sh"; else echo "FAIL identity.sh"; exit 1; fi
