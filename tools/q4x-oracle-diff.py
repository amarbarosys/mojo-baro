#!/usr/bin/env python3
"""Compare q4x Q4X_DUMP block sums with the llama.cpp eval-callback oracle.

usage: q4x-oracle-diff.py ORACLE.json RUN.log   prints name layer ours ref relerr
"""
import json, sys
ref = json.load(open(sys.argv[1]))
worst = 0.0
for line in open(sys.argv[2]):
    p = line.split()
    if len(p) != 4 or p[0] != "D":
        continue
    name, il, ours = p[1], p[2], float(p[3])
    r = ref.get(name, {}).get(il)
    if r is None:
        print(f"{name:22s} {il:>3s} {ours:14.4f}  (no ref)")
        continue
    rel = abs(ours - r) / max(abs(r), 1e-3)
    worst = max(worst, rel)
    print(f"{name:22s} {il:>3s} {ours:14.4f} {r:14.4f} {rel:9.2e}")
print(f"worst rel {worst:.3e}")
