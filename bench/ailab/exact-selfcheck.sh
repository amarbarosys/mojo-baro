#!/usr/bin/env bash
# knobs (env K=V inside the queued command): TEXT="plain prompt" (else 64 ids of a P4 unit from OFFSET, default 0), NPRED=40, NPROBS=5 (llama top-k logprobs per position), NOBF=1 (skip the bf16 variant)
# usage: gpu-wait run --room cpu --cores 8 --mem 16 --timeout 1800 -- env PATH=$PATH HOME=$HOME bash bench/ailab/exact-selfcheck.sh UNITS OUT
# P4b self-check of bench/ailab/exact-ref.py BEFORE it judges anyone: a CPU llama (f32 KV, greedy) continues the first 64 prompt ids of one P4 unit
# for 40 tokens; the exact model, teacher-forced on those ids, must name the same token wherever its top-1/top-2 margin exceeds 1.0 and at >= 95%
# of all positions, else FAIL (the oracle is wrong, or llama differs from the model more than numerics allow). Also runs the --emb bf16 variant
# (the engine pack's embedding precision) and prints both. Model run: queue only.
set -euo pipefail
cd "$(dirname "$0")/../.."
units=$(realpath "${1:?usage: exact-selfcheck.sh UNITS OUT}"); out=$(realpath -m "${2:?}")
[ -n "${GPU_WAITING_ROOM_JOB:-}" ] || { echo "FAIL gate: not inside a gpu-wait job (--room cpu)"; exit 1; }
mkdir -p "$out"; export LLAMA_ENV=$out/llama.env
trap 'bench/ailab/llama.sh down > /dev/null 2>&1 || :' EXIT
G=$HOME/Models/ornith-1.5-9b-q4_K_M/Ornith-1.5-9B-Q4_K_M.gguf
unit=$(ls "$units"/*.ref.json | head -1)
bench/ailab/llama.sh up --ngl 0 --parallel 1 --kv f32 --port 18462 > "$out/up.log" 2>&1 || { tail -3 "$out/up.log"; echo "FAIL up: see $out/up.log"; exit 1; }
python3 -I - "$unit" "$out/short.json" "${TEXT:-}" "${NPRED:-40}" "${OFFSET:-0}" "${NPROBS:-0}" "$out/llama-gap.json" <<'PY'
import json, sys, urllib.request
u = json.load(open(sys.argv[1])); o = int(sys.argv[5]); p = u["prompt_ids"][o : o + 64]
if sys.argv[3]:  # TEXT knob: a plain-text prompt (no special tokens), tokenized by llama itself
    t = urllib.request.Request("http://127.0.0.1:18462/tokenize", json.dumps({"content": sys.argv[3], "add_special": False}).encode(), {"Content-Type": "application/json"})
    p = json.load(urllib.request.urlopen(t, timeout=60))["tokens"]
r = urllib.request.Request("http://127.0.0.1:18462/completion", json.dumps({"prompt": p, "n_predict": int(sys.argv[4]), **({"n_probs": int(sys.argv[6])} if int(sys.argv[6]) else {}), "temperature": 0, "top_k": 1, "return_tokens": True}).encode(), {"Content-Type": "application/json"})
jr = json.load(urllib.request.urlopen(r, timeout=300)); ids = jr["tokens"]
if int(sys.argv[6]):  # llama's own top-1 minus top-2 logprob per generated position (small = llama itself is unsure)
    gaps = []
    for e in jr.get("completion_probabilities", []):
        t = e.get("top_logprobs") or e.get("probs") or []
        lp = sorted((x.get("logprob", x.get("prob", 0)) for x in t), reverse=True)
        gaps.append(round(lp[0] - lp[1], 3) if len(lp) > 1 else None)
    json.dump(gaps, open(sys.argv[7], "w"))
json.dump({"prompt_ids": p, "ref_ids": ids}, open(sys.argv[2], "w")); print(f"llama CPU: {len(p)} prompt ids, {len(ids)} greedy ids"); print("prompt ids", len(p))
PY
bench/ailab/llama.sh down > /dev/null
python3 bench/ailab/exact-ref.py --gguf "$G" --unit "$out/short.json" --out "$out/exact.json" 2> "$out/exact.err" | tail -1
if [ "${NOBF:-0}" != 1 ]; then python3 bench/ailab/exact-ref.py --gguf "$G" --unit "$out/short.json" --out "$out/exact-bf16.json" --emb bf16 2> "$out/exact-bf16.err" | tail -1; fi
python3 -I - "$out/exact.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); P = d["positions"]
clear = [p for p in P if p["margin"] > 1.0]; ok = sum(p["argmax"] == p["forced"] for p in clear); allok = d["agree"]
print(f"self-check: exact vs llama: all {allok}/{len(P)} ({100*allok/len(P):.1f}%), margin > 1.0: {ok}/{len(clear)}; forced-id rank > 0 at {[p['i'] for p in P if p['forced_rank'] > 0][:10]}")
try:  # NPROBS: where exact and llama disagree, how sure was llama itself
    gaps = json.load(open(sys.argv[1].replace("exact.json", "llama-gap.json")))
    print("disagreements (position: llama top1-top2 logprob gap, exact margin):", [(p["i"], gaps[p["i"]] if p["i"] < len(gaps) else None, round(p["margin"], 2)) for p in P if p["argmax"] != p["forced"]])
except OSError:
    pass
if len(clear) == 0 or ok != len(clear) or allok < 0.95 * len(P):
    sys.exit("FAIL self-check: the oracle does not reproduce llama where the model is clear")
print("PASS exact-selfcheck")
PY
