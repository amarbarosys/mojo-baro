#!/usr/bin/env python3
import hashlib, json, struct, sys
from pathlib import Path

src = Path("/home/mario/Models/Qwen4-35B-A3B-Dflash2/model.safetensors")
out = Path("/home/mario/Projects/mojo/mojo-baro/.work/dflash2-qwen4/draft-pack")
out.mkdir(parents=True, exist_ok=True)

with src.open("rb") as f:
    hdr_len = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    data_start = 8 + hdr_len

    pack_path = out / "pack.bin"
    index_lines = []
    offset = 0
    with pack_path.open("wb") as pf:
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            s0, s1 = meta["data_offsets"]
            nbytes = s1 - s0
            f.seek(data_start + s0)
            buf = f.read(nbytes)
            pf.write(buf)
            shape = "x".join(map(str, meta["shape"]))
            index_lines.append(f"{name}\t{meta['dtype']}\t{shape}\t{offset}\t{nbytes}")
            offset += nbytes

(out / "index.txt").write_text("\n".join(index_lines) + "\n")
sha = hashlib.sha256(pack_path.read_bytes()).hexdigest()
(out / "identity.json").write_text(json.dumps({
    "pack_sha256": sha,
    "pack_bytes": offset,
    "source": str(src),
}, indent=2) + "\n")
print(f"OK tensors={len(index_lines)} bytes={offset} sha256={sha[:16]}")
