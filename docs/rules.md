# Rules

`what broke -> the rule`

- Lane `ablate` added `sv, sv_on` to `mega_token_q4_k`; three benches kept the old arity and failed to build ("Wrong number of arguments to enqueue") -> a kernel signature change greps every `enqueue_function[<kernel>]` caller, bench/ included, in the same commit.
- `tools/kernel-census.mojo` did not scan `serve/window.mojo`, so a kernel launched only there read as an orphan -> a new launch site joins the census caller list in the commit that adds it.
- Syncing vendored `uregex/` from main alone broke `serve/tokenizer.mojo` (`to_codepoints` moved) -> take a main-side sync commit whole (`git show --stat <sha>`), never one directory of it.
- Lane added 8 `BARO_*` env vars without `docs/settings-template.toml` entries -> every new `getenv("BARO_*")` gets a template entry in the same commit; `tools/settings-check.py` gates it.
- Lane had no `exchange/lane-<NAME>-report.md` and no preflight stamp, so `lane-merge` refused it -> a lane is not done until `lane-merge <branch>` prints READY.
