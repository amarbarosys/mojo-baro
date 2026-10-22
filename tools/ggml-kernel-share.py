#!/usr/bin/env python3
"""Per-token kernel time from a rocprofv3 kernel_trace CSV (llama-bench tg phase, 128 tokens)."""
import csv, re, sys, collections
path, ntok = sys.argv[1], int(sys.argv[2])
tot = collections.Counter(); cnt = collections.Counter(); first = last = None
with open(path) as f:
    r = csv.DictReader(f)
    for row in r:
        s, e = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
        name = re.sub(r"\(.*", "", row["Kernel_Name"])[:90]
        tot[name] += e - s; cnt[name] += 1
        first = s if first is None else min(first, s); last = e if last is None else max(last, e)
T = sum(tot.values())
print(f"kernels {len(tot)}  gpu busy {T/1e6/ntok:.3f} ms/token  wall {(last-first)/1e6/ntok:.3f} ms/token")
for name, t in tot.most_common(14):
    print(f"{t/1e6/ntok:7.3f} ms/tok  {cnt[name]/ntok:6.1f} calls/tok  {100*t/T:5.1f}%  {name}")
