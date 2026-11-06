# Rules: what broke -> the rule

- Told a partner a file was committed while `briefs/` is gitignored and the commit had failed -> run `git check-ignore -v PATH` before promising a commit, and say "committed" only after `git log -1` shows the hash (2026-11-06, ailab split).
