#!/usr/bin/env bash
# Model bring-up fail-fast gate: pack -> build -> forced agreement -> serve smoke.
# First failure stops the chain (later stages prove nothing on a broken base).
# Usage:
#   PACK=.work/<pack> ENGINE=.work/<engine> bash bench/model-bringup-gate.sh
#   PROMPT_IDS=... REF_IDS=... FORCED_MIN=220 bash bench/model-bringup-gate.sh
# GPU stages re-exec under gpu-wait unless BRINGUP_SKIP_GPU=1 (CPU stages only)
# or EXPLORE=1 (verdict capped UNVERIFIED, exit 3). Stop the resident serve
# first (bench/qwen-harness-loop/stop_muse_serve.sh): never queue behind it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
FAIL(){ echo "FAIL $1: $2"; exit 1; }
note(){ echo "note $1: $2"; }

[[ -n "${PACK:-}" && -d "${PACK:-}" ]] || FAIL pack "PACK unset or missing (want pack dir with profile.mojo/tokenizer.json/chat_template.jinja)"
[[ -r "$PACK/profile.mojo" ]] || FAIL pack "missing $PACK/profile.mojo"
[[ -r "$PACK/tokenizer.json" ]] || FAIL pack "missing $PACK/tokenizer.json (tokenizer parity cannot start)"
[[ -r "$PACK/chat_template.jinja" ]] || FAIL pack "missing $PACK/chat_template.jinja"
grep -q "TMAX" "$PACK/profile.mojo" || FAIL pack "profile.mojo has no TMAX (packtool dims not recorded)"
TMAX=$(grep -oE "TMAX = [0-9]+" "$PACK/profile.mojo" | grep -oE "[0-9]+" | head -1)
echo "PASS pack: $PACK TMAX=${TMAX:-?} ships profile/tokenizer/template"

if [[ -z "${ENGINE:-}" || ! -x "${ENGINE:-}" ]]; then
  FAIL build "ENGINE unset/not executable (build first: ./.venv/bin/mojo build serve/muse_glimmer.mojo -D DFLASH_MUSE -I $PACK -I . -I kernels -o ${ENGINE:-.work/engine})"
fi
echo "PASS build: $ENGINE present ($(stat -c %s "$ENGINE") bytes)"

if [[ "${BRINGUP_SKIP_GPU:-0}" == "1" ]]; then
  note gpu-stages "BRINGUP_SKIP_GPU=1: forced/serve stages skipped (verdict partial)"
  exit 0
fi
if [[ "${BRINGUP_IN_GPU:-0}" != "1" ]]; then
  if gpu-wait list 2>/dev/null | grep -q "baro-serve"; then
    FAIL gpu-window "muse serve holds the GPU; stop it first (bench/qwen-harness-loop/stop_muse_serve.sh), never queue behind it"
  fi
  echo "re-exec under gpu-wait..."
  BRINGUP_IN_GPU=1 gpu-wait run --exclusive --vram 21 --timeout 900 -- bash bench/model-bringup-gate.sh
  exit 0
fi

# --- GPU stages (inside gpu-wait) ---
[[ -n "${PROMPT_IDS:-}" && -r "${PROMPT_IDS:-}" ]] || FAIL forced "PROMPT_IDS unset/missing (need ids file from llama tokenization: tokenizer-parity fixture)"
[[ -n "${REF_IDS:-}" && -r "${REF_IDS:-}" ]] || FAIL forced "REF_IDS unset/missing (need llama greedy ref ids for teacher forcing)"
FORCED_MIN="${FORCED_MIN:-220}"
TOTAL=0; AGREE=0
for p in $(echo "$PROMPT_IDS" | tr ',' ' '); do
  r="${REF_IDS%.ids}"; r="$(dirname "$REF_IDS")/$(basename "$p" .ids).ref.ids"
  [[ -r "$r" ]] || r="$REF_IDS"
  out=$(env MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 BARO_PACK="$PACK" BARO_PROMPT="$p" BARO_FORCE="$r" BARO_GEN=256 timeout 300 "$ENGINE" 2>&1 | grep -E "forced agreement" || true)
  [[ -n "$out" ]] || FAIL forced "no forced-agreement line for $p (engine died? see run log)"
  a=$(echo "$out" | grep -oE "[0-9]+ / [0-9]+" | awk '{print $1}'); t=$(echo "$out" | grep -oE "[0-9]+ / [0-9]+" | awk '{print $3}')
  AGREE=$((AGREE+a)); TOTAL=$((TOTAL+t)); echo "  $p: $out"
done
[[ "$TOTAL" -gt 0 ]] || FAIL forced "zero forced tokens scored"
[[ "$AGREE" -ge "$FORCED_MIN" ]] || FAIL forced "agreement $AGREE/$TOTAL below FORCED_MIN=$FORCED_MIN (numeric parity broken: bisect by layer/kernel, do not proceed to serve stages)"
echo "PASS forced: agreement $AGREE/$TOTAL (min $FORCED_MIN)"

if [[ -n "${SERVE_SMOKE:-}" && "${SERVE_SMOKE:-0}" == "1" ]]; then
  curl -s -m3 "${SERVE_URL:-http://127.0.0.1:8095}/health" >/dev/null 2>&1 || FAIL serve-smoke "serve not reachable at ${SERVE_URL:-http://127.0.0.1:8095} (start it first; smoke proves the omp-shaped path, not CLI)"
  python3 - "$AGREE" <<'PY' || FAIL serve-smoke "omp-shaped /responses replay failed (adapter? template? see serve log)"
import json,sys,urllib.request
body={"model":"x","input":[{"type":"reasoning","summary":[]},{"type":"message","role":"user","content":[{"type":"input_text","text":"What is 2+3? Just the number."}]}],"max_output_tokens":16000}
u=sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:8095"
for path in ("/responses","/v1/responses"):
    try:
        r=urllib.request.urlopen(urllib.request.Request(u+path,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}),timeout=240)
        d=json.loads(r.read()); print("PASS serve-smoke",path,"status",r.status)
    except Exception as e:
        print("FAIL",path,repr(e)[:160]); sys.exit(1)
PY
  echo "PASS serve-smoke: omp-shaped request replayed 200"
else
  note serve-smoke "SERVE_SMOKE!=1: skipped (set SERVE_SMOKE=1 with serve up to prove the front-end path)"
fi

if [[ -z "${KERNEL_TUNING_RECEIPT:-}" || ! -r "${KERNEL_TUNING_RECEIPT:-}" ]]; then
  FAIL kernel-tuning "no finetuned-kernel receipt (want wavewait classes.txt or tuning log for this model's hot kernel; generic kernels are baseline only, protocol:model-bring-up)"
fi
echo "PASS kernel-tuning: receipt $KERNEL_TUNING_RECEIPT"

if [[ "${EXPLORE:-0}" == "1" ]]; then echo "UNVERIFIED explore run (not a pass)"; exit 3; fi
echo "PASS model-bringup-gate: pack/build/forced(+smoke if enabled) green"
