# Settings lane report, 2026-12-02

The settings lane added a browser settings page, a generated settings catalog, and an API with supervised apply and rollback. This report covers the work committed on the lane.

| Goal | Delivered | Evidence |
| --- | --- | --- |
| Explain every setting | Catalog summaries, audited defaults, settings template, and group coverage for the Face UI | [Data report](2026-12-02-settings/data.md) |
| Browse and stage settings | Generated web catalog, change bar, keyboard focus handling, and per-request settings in chat | [GUI report](2026-12-02-settings/gui.md) |
| Save and apply settings | Validated settings routes, sensitive and locked key handling, and supervised restart with rollback to the running settings | [Server report](2026-12-02-settings/server.md) |
| Detect drift | CI checks for setting names, generated GUI data, audit coverage, web assets, supervisor syntax, and documentation | [Tooling report](2026-12-02-settings/tooling.md), [docs report](2026-12-02-settings/docs.md) |

The coordinator ran `run-tests.sh` on commit `cdea7ee`. The suite reported `FAIL: 0` and exited 0. [Run-tests receipt](../../exchange/receipts/settings/run-tests.log)

The server report records a stub exercise and a real-engine HTTP check. The GUI report records browser checks. The tooling and docs reports give individual check and falsifier results for their recorded trees. Those receipts cover the revisions tested at the time.

Review fixes included using the actual start host for readiness polling, restoring the settings the previous process ran with on rollback, refusing rebound hosts, hiding secrets, and sending each chat message once. The restart check now asserts the real answer after recovery.

UNVERIFIED at lane close: a real profile build with saved flags, a pack override, downstream phone and amarbaro-cua clients, browser coverage for busy and write-disabled servers and restart mode none, Enter and Space activation, real-phone rendering, Lighthouse, and screen-reader behavior. Run preflight against the final committed lane tree before merging.
