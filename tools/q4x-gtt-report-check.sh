#!/usr/bin/env bash
# Builds tools/q4x-gtt-report.mojo and checks it against the expected output of its Python oracle (tools/tests/q4x-gtt-report, 3 runs: arm A spike, arm B clean, an old
# record without memory fields). The expected file was produced by the Python tool before it was deleted (git history: the commit that adds this file).
# A threshold that must change the output proves the diff can fail. usage: tools/q4x-gtt-report-check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
B=.work/q4x-gtt-report; F=tools/tests/q4x-gtt-report
./.venv/bin/mojo build tools/q4x-gtt-report.mojo -I . -I "$HOME/iTools/lib/mojo" -o "$B" > .work/q4x-gtt-report.build.log 2>&1 || { echo "FAIL build: see .work/q4x-gtt-report.build.log"; exit 1; }
"$B" "$F" | cmp -s - "$F/expected.txt" || { echo "FAIL fixture: output differs from $F/expected.txt"; "$B" "$F" | diff - "$F/expected.txt" | head -10; exit 1; }
if "$B" "$F" --spike-gb 30 | cmp -s - "$F/expected.txt"; then echo "FAIL falsifier: --spike-gb 30 left the output unchanged, the check cannot fail"; exit 1; fi
echo "PASS q4x-gtt-report: fixture identical to the oracle's output, threshold change detected"
