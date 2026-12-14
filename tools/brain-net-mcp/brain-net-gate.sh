#!/usr/bin/env bash
set -euo pipefail
BN="$HOME/iTools/brain-net/brain-net"
if [ ! -x "$BN" ]; then
  echo "FAIL brainnet_gate: missing $BN" >&2
  exit 1
fi
out=$("$BN" doctor 2>/dev/null) || { echo "FAIL brainnet_gate: doctor failed" >&2; exit 1; }
echo "$out" | python3 -c "import sys,json; d=json.load(sys.stdin); 
assert d.get('ok') is True, d
print('PASS brainnet_gate: ok root='+d.get('root',''))" || { echo "FAIL brainnet_gate: not ok" >&2; exit 1; }
