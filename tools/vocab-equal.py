"""Do two GGUFs share a tokenizer? Compares tokenizer.ggml.* arrays (tokens, merges, token_type) and the special ids.
Prints one line per key and `PASS`/`FAIL k keys`; exit code is the verdict. Usage: vocab-equal.py A.gguf B.gguf"""
import hashlib, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "iTools/llm/gguf-kv"))
from gguf_kv import read_kv

a, b = (read_kv(Path(p)) for p in sys.argv[1:3])
keys = sorted(k for k in set(a) | set(b) if k.startswith("tokenizer.ggml.") and k != "tokenizer.ggml.scores")
bad = []
for k in keys:
    va, vb = a.get(k), b.get(k)
    h = lambda v: hashlib.sha256(repr(v).encode()).hexdigest()[:12]
    n = lambda v: len(v) if isinstance(v, list) else v
    ok = va == vb
    print(f"{'ok  ' if ok else 'DIFF'} {k} A {n(va)} {h(va)} B {n(vb)} {h(vb)}")
    if not ok:
        bad.append(k)
print("PASS tokenizer arrays identical" if not bad else f"FAIL {len(bad)} keys: {' '.join(bad)}")
sys.exit(1 if bad else 0)
