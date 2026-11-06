# Rules: what broke -> the rule

- Told a partner a file was committed while `briefs/` is gitignored and the commit had failed -> run `git check-ignore -v PATH` before promising a commit, and say "committed" only after `git log -1` shows the hash (2026-11-06, ailab split).
- `gpu-wait` re-quotes an inline queued command (`echo $$ > pidfile` wrote `$`) and starts it in a clean env (the stub engine lost `FAKE_OUT`) -> queue a generated script file, bake every knob into it, and read the arm back from the running process (2026-11-06, serve.sh CPU-room dry run).
- P0 bodies carry the runner's `max_tokens` 200 and the warm request failed the 16K floor -> any script that sends a P0 body floors `max_tokens` to 16000 in a copy first (serve.sh `warm-body.json`) (2026-11-06).
- A lifecycle check on a stub that honours stdin EOF cannot see an orphaned engine -> the stub needs a `STUB_STUCK` mode that ignores EOF; `serve-selftest.sh kill-stuck` failed before PDEATHSIG and passes after (2026-11-06).
