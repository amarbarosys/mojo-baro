#!/usr/bin/env bash
# usage: bench/b4-verdict-check.sh
#
# CPU-only check of bench/b4-cross-host.sh's verdict block: extracts it and feeds
# synthetic results.json rows. Cases: direction calls met (PASS), a called
# profile lost (FAIL), cached_tokens off (VOID), ids mismatch (FAIL), B4-mini
# breakeven band missed (FAIL).
set -euo pipefail
cd "$(dirname "$0")/.."
t=.work/b4-verdict-check; rm -rf "$t"; mkdir -p "$t"
awk '/^python3 - "\$out" "\$commonfile" "\$P"/{f=1;next} f&&/^PY$/{f=0} f' bench/b4-cross-host.sh > "$t/verdict.py"
[ -s "$t/verdict.py" ] || { echo "FAIL extract: verdict block not found in bench/b4-cross-host.sh"; exit 1; }
python3 - "$t" <<'PY'
import json, pathlib, subprocess, sys
t = pathlib.Path(sys.argv[1]); (t / "P").write_text(" ".join(["1"] * 100)); (t / "ck").write_bytes(b"x" * 1000)
def rows(pay10=1.0, rec=3.0, cached=99, ids=True):
    return [dict(profile=prof, item=it, payload_s=pay, recipe_s=rec, ids_match=ids, sha_match=True, cached_tokens=cached)
            for prof, pay in [("unshaped", 1.0), ("100mbit", 40.0), ("1gbit", 5.0), ("10gbit", pay10)]
            for it in ("q1", "q2", "q3")]
calls = "100mbit=recipe,1gbit=none,10gbit=payload"
cases = {"pass": (rows(), calls, 0, "PASS"), "miss": (rows(pay10=9.0), calls, 1, "FAIL"),
         "void": (rows(cached=5), calls, 1, "VOID"), "ids": (rows(ids=False), calls, 1, "FAIL"),
         "mini": (rows(), "", 1, "FAIL")}
bad = []
for name, (r, pred, want_rc, want_v) in cases.items():
    d = t / name; d.mkdir(); (d / "results.json").write_text(json.dumps(r))
    p = subprocess.run([sys.executable, t / "verdict.py", d, t / "ck", t / "P", pred], capture_output=True, text=True)
    got = (p.stdout.split() or ["none"])[-1]
    if p.returncode != want_rc or got != want_v:
        bad.append(f"{name} (rc {p.returncode} verdict {got}, want {want_rc} {want_v})")
if bad:
    print(f"FAIL {len(bad)}/{len(cases)} {'; '.join(bad)}"); sys.exit(1)
print(f"PASS b4-verdict-check {len(cases)}/{len(cases)}")
PY
# Per-profile rows block: payload_s = transfer + the GPU-phase fork_s, sha per profile.
awk '/^  python3 - "\$out" "\$prof" "\$xfer_s" "\$match"/{f=1;next} f&&/^PY$/{f=0} f' bench/b4-cross-host.sh > "$t/rows.py"
[ -s "$t/rows.py" ] || { echo "FAIL extract: rows block not found in bench/b4-cross-host.sh"; exit 1; }
mkdir -p "$t/rows"; echo '[{"item": "q1", "fork_s": 0.5, "recipe_s": 16.0, "ids_match": true, "cached_tokens": 99}]' > "$t/rows/measured.json"
python3 "$t/rows.py" "$t/rows" 1gbit 5.25 PASS > /dev/null; python3 "$t/rows.py" "$t/rows" 10gbit 0.75 FAIL > /dev/null
python3 - "$t/rows/results.json" <<'PY'
import json, sys
got = [(r["profile"], r["payload_s"], r["sha_match"]) for r in json.load(open(sys.argv[1]))]
if got != [("1gbit", 5.75, True), ("10gbit", 1.25, False)]:
    print(f"FAIL rows: {got}"); sys.exit(1)
print("PASS b4-rows-check 2/2")
PY
rm -rf "$t"
