#!/usr/bin/env bash
set -euo pipefail
cd /home/mario/Projects/mojo/mojo-baro-lanes/cpu-tier
echo "== inside sandbox: GPU device nodes"
ls -la /dev/kfd /dev/dri 2>&1 || true
ls /dev | tr '\n' ' '; echo
BARO_TMAX=16384 ./.work/baro-front ./.work/cpu-engine-s5/engine_cpu /home/mario/Projects/mojo/mojo-baro/.work/e11b-qwythos-pack --port 18181 > .work/s6/front.log 2>&1 &
fp=$!
for i in $(seq 1 120); do curl -s localhost:18181/health > .work/s6/health.json 2>/dev/null && grep -q . .work/s6/health.json && break; sleep 1; done
echo "== health: $(cat .work/s6/health.json)"
ep=$(pgrep -P $fp | head -1 || true)
echo "== engine pid $ep cmd $(tr '\0' ' ' < /proc/$ep/cmdline 2>/dev/null)"
echo "== GPU libraries mapped by the engine: $(grep -cE 'hsa|amdhip|rocm|libMGP|kfd|/dev/dri' /proc/$ep/maps 2>/dev/null || echo none)"
curl -s -m 900 localhost:18181/v1/chat/completions -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"Name the three largest planets of the solar system, in one line."}],"max_tokens":16000,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' > .work/s6/chat.json
echo "== chat reply"; cat .work/s6/chat.json; echo
kill $fp; wait $fp 2>/dev/null || true
