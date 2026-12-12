#!/usr/bin/env bash
# usage: bench/gkp-plaquette.sh
# Classical CPU benchmark/receipt for tools/gkp-plaquette/qed3_oracle.py
# (compact U(1) 1-plaquette oracle, arXiv:2609.00167). Runs the four checks
# plus runtime scaling and writes exchange/receipts/gkp-plaquette/bench.json
# with env readback (bench/PROTOCOL-RULES.md P1). CPU timing only: no GPU,
# no wavewait. Exits non-zero when any check fails (receipt still written).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p exchange/receipts/gkp-plaquette
./.venv/bin/python tools/gkp-plaquette/qed3_oracle.py --bench exchange/receipts/gkp-plaquette/bench.json
