#!/usr/bin/env python3
"""Request-line and engine-output helper of bench/feat/spark/check.sh (an oracle-side parser, no engine logic).

  reqs.py req ID IDSFILE N [--json '{"k":v}'] [--force FILE] [--topk K]   one serve request line
  reqs.py ids OUT ID                    generated token ids of request ID, space separated
  reqs.py pred OUT ID                   engine prediction per step (first id of each logits_topk line)
  reqs.py done OUT ID KEY               value of KEY in the done line of request ID ("" when absent)
  reqs.py ready OUT KEY                 value of KEY in the ready line ("" when absent)
  reqs.py err OUT ID                    error text of request ID ("" when none)
  reqs.py agree FORCEFILE PREDFILE      "a/b" agreement of two id lists (b = min length)
"""
import json
import sys


def load_ids(path):
    out = []
    for tok in open(path).read().replace(",", " ").split():
        out.append(int(tok))
    return out


def lines(path):
    for ln in open(path, errors="replace"):
        ln = ln.strip()
        if ln.startswith("{"):
            try:
                yield json.loads(ln)
            except ValueError:
                pass


def main():
    a = sys.argv[1:]
    cmd = a[0]
    if cmd == "req":
        rid, ids, n = int(a[1]), load_ids(a[2]), int(a[3])
        d = {"id": rid, "prompt": ids, "n": n}
        i = 4
        while i < len(a):
            if a[i] == "--json":
                d.update(json.loads(a[i + 1]))
            elif a[i] == "--force":
                d["force"] = load_ids(a[i + 1])
            elif a[i] == "--topk":
                d["logits_topk"] = int(a[i + 1])
            else:
                sys.exit("reqs.py req: unknown option " + a[i])
            i += 2
        print(json.dumps(d, separators=(",", ":")))
    elif cmd == "ids":
        print(" ".join(str(o["tok"]) for o in lines(a[1]) if o.get("id") == int(a[2]) and "tok" in o))
    elif cmd == "pred":
        print(" ".join(str(o["logits_topk"][0]["id"]) for o in lines(a[1]) if o.get("id") == int(a[2]) and "logits_topk" in o))
    elif cmd == "done":
        for o in lines(a[1]):
            if o.get("id") == int(a[2]) and o.get("done"):
                v = o.get(a[3], "")
                print(v if not isinstance(v, (dict, list)) else json.dumps(v))
                return
        print("")
    elif cmd == "ready":
        for o in lines(a[1]):
            if o.get("ready"):
                v = o.get(a[2], "")
                print(v if not isinstance(v, (dict, list)) else json.dumps(v))
                return
        print("")
    elif cmd == "err":
        for o in lines(a[1]):
            if o.get("id") == int(a[2]) and "error" in o:
                print(o["error"])
                return
        print("")
    elif cmd == "agree":
        f, p = load_ids(a[1]), load_ids(a[2])
        n = min(len(f), len(p))
        print("%d/%d" % (sum(1 for i in range(n) if f[i] == p[i]), n))
    else:
        sys.exit("reqs.py: unknown command " + cmd)


if __name__ == "__main__":
    main()
