# Article 06 claims: every number in `docs/articles/06-flash-next-on-24gb.md`

Method (`verify-ai-work`: source over summary). Each row is one sentence or number of the article, the value as the
source prints it, and the source line that carries it. `exchange/receipts/article06/claims-check.py` holds the same
rows as data; it opens each source, finds the line by a regular expression that must match the value, and writes this
table (`python3 -I exchange/receipts/article06/claims-check.py --write`). A row whose line is not found prints FAIL
and the script exits 1; the last run printed `187 claims, 0 FAIL`.

- **CHECKED**: the cited line matches the value, and I read the line. Where a lane report quotes a receipt, the table
  medians were also recomputed from the raw A/B receipts (`recompute-medians.py`, output `recompute-medians.txt`), and the
  model sizes from the GGUF headers (`gguf-sizes.py`, `gguf-sizes.txt`).
- **CHANGED**: the article says something other than the brief's thesis or outline, because the source does.
  The six changes: 63 GB is 66.4 GB (two shards, 66,423,878,624 bytes); "seven rounds" is five rounds with a
  before/after in the chain; "119 to 17" carries its instrument (17 on the profile line at the first r3c commit, 18
  in the final binary's gate job, about 20 on the generation-only timer); "output byte-identical" is token ids equal on
  both 16K prompts plus a byte test of the kernel at nine lengths; NVMe "1.4 to 2.8 GB/s" is 1.4 to 2.4 at expert-sized
  pieces (2.8 is the 64 MB row); the Q2_0 lane bandwidth after r3b is 332 GB/s in the raw trace and 333 in the lane report.
- **DERIVED**: arithmetic recomputed by the script.
- Paths are repo-relative. `commit X body line N` is the Nth line of `git log -1 --format=%B X`.

