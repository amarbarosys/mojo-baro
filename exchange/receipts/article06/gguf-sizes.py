import os, re, collections
from gguf import GGUFReader
d = os.environ["PACK_DIR"]
tot = collections.Counter(); cnt = collections.Counter(); layers = set(); fsize = {}
for i in (1, 2):
    p = f"{d}/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-0000{i}-of-00002.gguf"
    fsize[i] = os.path.getsize(p)
    for t in GGUFReader(p).tensors:
        m = re.match(r"blk\.(\d+)\.", t.name)
        if m: layers.add(int(m.group(1)))
        kind = "experts" if "_exps" in t.name else ("per_layer_token_embd" if t.name.startswith("per_layer_token_embd") else "other")
        tot[(i, kind)] += int(t.n_bytes); cnt[(i, kind)] += 1
        if t.name == "blk.0.ffn_gate_exps.weight": print("blk.0.ffn_gate_exps.weight shape", [int(x) for x in t.shape], t.tensor_type.name)
print("layers", len(layers), "first", min(layers), "last", max(layers))
for k, v in sorted(tot.items()): print("shard", k[0], k[1], "bytes", v, "GB", round(v / 1e9, 2), "tensors", cnt[k])
print("file bytes", fsize, "sum", sum(fsize.values()), "GB", round(sum(fsize.values()) / 1e9, 2), "GiB", round(sum(fsize.values()) / 2**30, 2))
