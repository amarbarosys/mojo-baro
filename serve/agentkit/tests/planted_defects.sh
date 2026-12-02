#!/usr/bin/env bash
# Plants one defect at a time into a committed agentkit source file, runs the lib tests, expects a failure, restores.
# usage: planted.sh   (from the lane worktree; edits only serve/agentkit/src/{toolwire,policy,profile,mcp}.rs, restored by git checkout)
set -uo pipefail
export CARGO_TARGET_DIR=$PWD/.work/agent-target-kit
M=serve/agentkit/Cargo.toml
S=serve/agentkit/src
fail=0
plant() { # label file sed-expr test-filter
  local label=$1 file=$S/$2 expr=$3 filter=$4
  git diff --quiet -- "$file" || { echo "FAIL $label: $file has uncommitted changes, refusing"; fail=1; return; }
  sed -i "$expr" "$file"
  if git diff --quiet -- "$file"; then echo "FAIL $label: the sed did not change $file (defect not planted)"; fail=1; return; fi
  if [ "${filter#@}" != "$filter" ]; then out=$(cargo test --offline --manifest-path $M --test "${filter#@}" 2>&1); else out=$(cargo test --offline --manifest-path $M --lib "$filter" 2>&1); fi
  git checkout -- "$file"
  if grep -q "error\[" <<<"$out"; then echo "FAIL $label: planted defect did not compile"; fail=1; return; fi
  failed=$(grep -E "^test .* FAILED" <<<"$out" | sed 's/^test \(.*\) \.\.\. FAILED/\1/' | tr '\n' ' ')
  if [ -n "$failed" ]; then echo "OK   $label -> failed: $failed"; else echo "FAIL $label: tests still pass with the defect planted"; fail=1; fi
}
plant "qwen/hermes parameter value read as string" toolwire.rs '0,/let value: Value = serde_json::from_str(pval).unwrap_or_else(|_| Value::String(pval.to_string()));/s//let value: Value = Value::String(pval.to_string());/' toolwire
plant "hermes JSON-string arguments dropped" toolwire.rs '0,/Some(Value::String(t)) => serde_json::from_str(&t).ok()?,/s//Some(Value::String(_)) => Map::new(),/' toolwire
plant "llama accepts any name" toolwire.rs 's/if names.is_some_and(|n| !n.iter().any(|x| \*x == name)) {/if false \&\& names.is_some_and(|n| !n.iter().any(|x| *x == name)) {/' toolwire
plant "spark value kept as string" toolwire.rs 's/args.insert(key.to_string(), serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string())));/args.insert(key.to_string(), Value::String(raw.to_string()));/' toolwire
plant "reasoning parsed as content" toolwire.rs 's/Some(i) => &text\[i + "<\/think>".len()..\],/Some(_) => text,/' toolwire
plant "judge ignores secrets" policy.rs 's/if holds_secret(s, ctx.secrets) {/if false \&\& holds_secret(s, ctx.secrets) {/' policy
plant "judge misses the agent route" policy.rs 's/t.contains("\/v1\/agent") \&\&/t.contains("\/v1\/agentX") \&\&/' policy
plant "pin does not win" policy.rs 's/out.insert(k.clone(), v.clone());/out.entry(k.clone()).or_insert(v.clone());/' policy
plant "private ranges allowed" policy.rs 's/} else if ip.is_private() {/} else if false \&\& ip.is_private() {/' policy
plant "fence leaves closing tags" policy.rs 's/let body = neutralise(text);/let body = text.to_string();/' policy
plant "profile class defaults to read" profile.rs 's/None => return Err(format!("{what}: missing class (read or mutate, no default)")),/None => Class::Read,/' profile
plant "stdio environment not cleared" mcp.rs 's/cmd.args(args).env_clear();/cmd.args(args);/' mcp
plant "process group not killed" mcp.rs 's/libc::kill(-self.pgid, libc::SIGKILL);/libc::kill(-self.pgid, 0);/' mcp
plant "no cut at the message-end token (Llama runaway)" toolwire.rs 's/let end = STOP_TOKENS.iter().filter_map(|s| t.find(s)).min().unwrap_or(t.len());/let end = t.len();/' @wire_fixtures
plant "spark template not detected" toolwire.rs 's/t.contains("<tool_call>") \&\& t.contains("<arg_key>")/t.contains("<tool_call>") \&\& t.contains("<arg_keyX>")/' @wire_fixtures
plant "llama template not detected" toolwire.rs 's/t.contains("\\"parameters\\"") \&\& t.contains/t.contains("\\"parametersX\\"") \&\& t.contains/' @wire_fixtures
plant "tool role never found" toolwire.rs 's/\["\\"tool\\"", "'"'"'tool'"'"'", /["\\"toolX\\"", "'"'"'toolX'"'"'", /' @wire_fixtures
git diff --quiet -- $S/toolwire.rs $S/policy.rs $S/profile.rs $S/mcp.rs && echo "restored: sources match HEAD"
[ $fail = 0 ] && echo "PLANTED OK: every defect failed a test" || { echo "FAIL planted: see above"; exit 1; }
