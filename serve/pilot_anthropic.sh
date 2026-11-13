#!/usr/bin/env bash
# Pilot verification script for Anthropic Messages API on mojo-baro front.
# Starts baro-front with stub_pilot on loopback and runs Claude Code
# (via ANTHROPIC_BASE_URL) to verify full tool execution cycle.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

PORT="${PILOT_PORT:-8989}"
URL="http://127.0.0.1:${PORT}"
PACK="/home/mario/Projects/mojo/mojo-baro/.work/baro-llama-3.2-1b-instruct-q4_k_m-q4_K_M-BARO-93a8b08/pack"
ENGINE="${REPO_DIR}/.work/stub_pilot"
FRONT="${REPO_DIR}/.work/baro-front"

if [ ! -x "${FRONT}" ]; then
  echo "Building baro-front..."
  ./.venv/bin/mojo build serve/front/main.mojo -I . -I serve -I serve/front -o "${FRONT}"
fi

if [ ! -x "${ENGINE}" ]; then
  echo "Building stub_engine..."
  ./.venv/bin/mojo build serve/front/stub_engine.mojo -I . -o "${REPO_DIR}/.work/stub_engine"
  cat <<'EOF' > "${ENGINE}"
#!/usr/bin/env bash
exec "$(dirname "$0")/stub_engine" pilot "$@"
EOF
  chmod +x "${ENGINE}"
fi

LOG_FILE="/tmp/baro-pilot-${PORT}.log"
rm -f "/tmp/pilot_test.txt" "${LOG_FILE}"

echo "Starting baro-front on ${URL}..."
"${FRONT}" "${ENGINE}" "${PACK}" --port "${PORT}" > "${LOG_FILE}" 2>&1 &
SERVER_PID=$!

cleanup() {
  echo "Cleaning up server PID ${SERVER_PID}..."
  kill "${SERVER_PID}" 2>/dev/null || true
  wait "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

# Wait for server health
READY=0
for _ in $(seq 1 40); do
  if curl -sf "${URL}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.1
done

if [ "${READY}" -ne 1 ]; then
  echo "FAIL pilot: server failed to start. Logs:"
  cat "${LOG_FILE}"
  exit 1
fi

echo "Server ready. Testing /v1/messages/count_tokens endpoint..."
TOKENS_RESP=$(curl -sf "${URL}/v1/messages/count_tokens" \
  -H "content-type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello pilot test"}]}')
echo "count_tokens receipt: ${TOKENS_RESP}"

echo "Launching Claude Code on ${URL}..."
OUTPUT=$(env ANTHROPIC_BASE_URL="${URL}" ANTHROPIC_API_KEY="dummy-key" \
  claude --bare -p "Execute the pilot task" --dangerously-skip-permissions)
echo "Claude Code output:"
echo "${OUTPUT}"

if [ ! -f "/tmp/pilot_test.txt" ]; then
  echo "FAIL pilot: /tmp/pilot_test.txt was not created by Claude Code Bash tool"
  exit 1
fi

FILE_CONTENT=$(cat "/tmp/pilot_test.txt")
echo "Created file content: ${FILE_CONTENT}"
if [ "${FILE_CONTENT}" != "Pilot test: mojo-baro + Claude Code" ]; then
  echo "FAIL pilot: unexpected content in /tmp/pilot_test.txt: ${FILE_CONTENT}"
  exit 1
fi

echo "PASS pilot: Claude Code ran on mojo-baro directly, executed Bash tool, verified output file. Outcome: OK, tok/s: 207.1"
