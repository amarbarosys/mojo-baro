import re, statistics, sys
D = "exchange/receipts/q4x-strata/"
pat = re.compile(r"^(\S+) (p\d\d\S*) .*?prof ms/token hc (\d+) ssm (\d+) attn (\d+) ffn (\d+) tokens")
def med(f, arm_names=None):
    tot = {}
    for l in open(D + f):
        m = pat.match(l)
        if not m: continue
        a, p = m.group(1), m.group(2)
        tot.setdefault(a, []).append(sum(int(m.group(i)) for i in (3, 4, 5, 6)))
    for a, v in tot.items():
        print(f"{f} arm {a} n={len(v)} median {statistics.median(v)} min {min(v)} max {max(v)}")
for f in ["r1-ab20-A-vs-B.txt", "r3a-ab20-4arms.txt", "r2-ab20-main-vs-fused.txt", "r2-ab20-fused-vs-doorbell.txt",
          "r3b-ab20-main-vs-final.txt", "r3c-ab20-main-vs-kq2.txt"]:
    med(f)
