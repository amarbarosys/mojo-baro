#!/usr/bin/env bash
# container-check.sh MODEL.gguf [IMAGE] [PORT]: the container user path. Start IMAGE serving MODEL with --host 0.0.0.0,
# wait for /health from the host, one chat (reply must contain Paris, finish_reason stop), stop the container.
# Under gpu-wait: gpu-wait run --timeout 1200 --vram 8 --mem 4 --shared -- bench/container-check.sh MODEL.gguf
set -euo pipefail
model=$(readlink -f "${1:?usage: container-check.sh MODEL.gguf [IMAGE] [PORT]}"); image=${2:-mojo-baro:easy}; port=${3:-18434}
name=baro-check-$port
gid() { getent group "$1" | cut -d: -f3; }
docker rm -f "$name" >/dev/null 2>&1 || true
docker run -d --name "$name" --device /dev/kfd --device /dev/dri --group-add "$(gid video)" --group-add "$(gid render)" \
  -v "$(dirname "$model")":/models:ro -v baro-check-cache:/cache -p "127.0.0.1:$port:8080" \
  "$image" serve "/models/$(basename "$model")" --host 0.0.0.0 --port 8080 > /dev/null
trap 'docker logs "$name" > "${TMPDIR:-.}/container-check-$port.log" 2>&1 || true; docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
code=000
for _ in $(seq 900); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$port/health" || true)
  [ "$code" = 200 ] && break
  [ "$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" = true ] || { docker logs "$name" 2>&1 | tail -20; echo "FAIL container: exited before /health"; exit 1; }
  sleep 1
done
[ "$code" = 200 ] || { docker logs "$name" 2>&1 | tail -20; echo "FAIL health: no 200 after 900 s"; exit 1; }
resp=$(curl -s --max-time 300 "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name the capital of France in one word."}],"max_tokens":16000,"temperature":0}')
text=$(jq -r '.choices[0].message.content // empty' <<<"$resp"); fin=$(jq -r '.choices[0].finish_reason // empty' <<<"$resp")
docker logs "$name" 2>&1 | grep -E '^(plain GGUF|\[[123]/3\])' || true
echo "reply: ${text:0:200}"
grep -qi paris <<<"$text" || { echo "FAIL chat: reply does not contain Paris: ${resp:0:400}"; exit 1; }
[ "$fin" = stop ] || { echo "FAIL chat: finish_reason=$fin"; exit 1; }
echo "PASS container-check $image $(basename "$model") finish=$fin"
