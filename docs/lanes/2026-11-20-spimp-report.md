# Lane spimp: spark implants hook passes on binaries rebuilt from the commit

The implants hook (`BARO_IMPLANTS` in `serve/spark.mojo`) passes its engine gate twice: on the agent's binaries and on
binaries rebuilt from a clean `git archive 68470f6`. With implants off, spark is byte-equal to the unmodified engine.

Branch `worktree-agent-a6c54149305aac86d`, rebased on main `1d17ccb`: `66b750a` (feature, was `68470f6`, same tree for
`serve/`), `48c63e2` (settings and census docs), this report.
Files: `serve/implants.mojo` (new), `serve/spark.mojo`, `serve/PROTOCOL.md`, `docs/settings*.toml`, `docs/KERNELS.md`.

## Receipts

- Engine gate (mojo-neuron `scripts/spark-implants-check.sh`), agent binaries:
  `docs/receipts/spimp/2026-11-19-gate.log`, PASS, exit 0.
- Engine gate, rebuilt binaries: `docs/receipts/spimp/2026-11-20-gate-rebuilt-68470f6.log`, PASS, exit 0. Hashes in
  `docs/receipts/spimp/2026-11-20-binaries.sha`. They differ from the agent's binaries; every gate number is identical:
  off byte-equal on 20 prompts, k=1 implant +2.719 on p01 and the other 19 byte-equal, tau 0.9999 +2.715, mutant +0.000.
- run-tests.sh (RUN_ALL=1, after `lane-prep`): rc=1, 3291 / 3297
  (`docs/receipts/spimp/2026-11-20-run-tests-summary.txt`). All 6 failures are in `serve/front/test_text.mojo`
  (`tokenizer-meta.json sha256 differs from the oracle's`, `sidecar names another gguf`; packs kq, bos, nochat).
- The 6 are main's, not this lane's: the committed `exchange/receipts/front/text-oracle.jsonl` predates the re-baked
  packs (`Ornith-1.5-9B-Q4_K_M-BARO-38e5113.gguf`); main's working tree holds the matching oracle, uncommitted. The
  lane's run-tests test_text binary against that oracle: PASS 3297 / 3297, rc=0
  (`docs/receipts/spimp/2026-11-20-test_text-current-oracle.txt`).
- ci-checks: the lane caused two failures, both fixed in `d339587` (settings-check PASS on both files, census
  `--check` PASS). Main fails two of its own today, bento drift and a stale `docs/OPERATE-AUDIT.md`.

## Not covered

- Implants ON is gated by one implant on Metis only. The fact verdict (6/20, keys cross-fire) is in mojo-neuron
  `docs/reports/2026-11-19-metis-implants.md`; it judges the keys, not this hook.
