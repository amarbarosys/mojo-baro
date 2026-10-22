#!/usr/bin/env python3
"""Summarize Q4X_MTP_TRACE records: D round step ids, V round layer token ids, M round layer id bytes."""
import collections
import sys

if len(sys.argv) != 2:
    raise SystemExit("usage: q4x-mtp-route-analysis.py TRACE")
draft = {}
routes = collections.defaultdict(list)
misses = collections.defaultdict(dict)
for number, raw in enumerate(open(sys.argv[1]), 1):
    fields = raw.split()
    if not fields:
        continue
    kind = fields[0]
    if kind == "D" and len(fields) >= 4:
        round_id, step = map(int, fields[1:3])
        draft[round_id, step] = set(map(int, fields[3:]))
    elif kind == "V" and len(fields) >= 6:
        round_id, layer, token = map(int, fields[1:4])
        routes[round_id].append((layer, token, set(map(int, fields[4:]))))
    elif kind == "M" and len(fields) == 5:
        round_id, layer, expert, size = map(int, fields[1:])
        misses[round_id][layer, expert] = size
    else:
        raise SystemExit(f"FAIL trace line {number}: malformed {kind!r} record")

rounds = sorted(set(routes) | set(misses))
if not rounds:
    raise SystemExit("FAIL trace: no verify routes or misses")
total_routes = matched_routes = total_miss_bytes = saved_bytes = 0
for round_id in rounds:
    selected = 0
    matched = 0
    ids_at = collections.defaultdict(set)
    for layer, token, ids in routes[round_id]:
        predicted = draft.get((round_id, token), set())
        selected += len(ids)
        matched += len(ids & predicted)
        ids_at[layer, token] |= ids
    miss_bytes = sum(misses[round_id].values())
    saved = 0
    for (layer, expert), size in misses[round_id].items():
        if any(expert in ids and expert in draft.get((round_id, token), set())
               for (route_layer, token), ids in ids_at.items() if route_layer == layer):
            saved += size
    total_routes += selected
    matched_routes += matched
    total_miss_bytes += miss_bytes
    saved_bytes += saved
    overlap = 100 * matched / selected if selected else 0
    coverage = 100 * saved / miss_bytes if miss_bytes else 0
    print(f"round {round_id}: route_overlap={overlap:.2f}% ({matched}/{selected}) "
          f"miss_bytes_saved={saved}/{miss_bytes} ({coverage:.2f}%)")
if not total_routes:
    raise SystemExit("FAIL trace: verify route count is zero")
print(f"total: route_overlap={100 * matched_routes / total_routes:.2f}% "
      f"({matched_routes}/{total_routes}) miss_bytes_saved={saved_bytes}/{total_miss_bytes} "
      f"({100 * saved_bytes / total_miss_bytes if total_miss_bytes else 0:.2f}%)")
