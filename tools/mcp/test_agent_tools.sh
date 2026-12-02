#!/usr/bin/env bash
# Gate: web-mcp and hercule-mcp over a pipe, no engine. Builds both (plus the no-mask hercule), then runs one matrix:
#   every hercule_read allowlist program once; every hard-deny line of docs/design/agent-lane.md section 8 through hercule_run
#   (each must be refused with a reason); the read-only allowlist's own refusals (shell characters, find -exec, git push, ...);
#   path escapes (.., absolute, symlink out of a root); writes outside the write roots; the secret masks (a known_hosts read, a
#   .claude.json read, a ~/.config listing, the token in the environment); web_fetch of file:// and other schemes.
# Planted defect: the same matrix against hercule-mcp-nomask (built with -D HERCULE_NO_MASK=1) must FAIL on the mask lines.
# Prints `PASS n/n`, or `FAIL <first failing line>`; exit non-zero on a fail. The token below is a dummy, never the real one.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD
OUT=.work/agent
WS=$REPO/$OUT/ws-test
command -v jq >/dev/null || { echo "FAIL setup: jq missing"; exit 1; }
tools/mcp/build-agent-tools.sh --plant > "$OUT/test-build.log" 2>&1 || { echo "FAIL build: see $OUT/test-build.log"; cat "$OUT/test-build.log"; exit 1; }
WEB=$OUT/web-mcp
GOOD=$OUT/hercule-mcp
BAD=$OUT/hercule-mcp-nomask
export CRAWL4AI_API_TOKEN=sekrit-test-token-123
XENV=()

rm -rf "$WS"
mkdir -p "$WS"
ln -s /etc/passwd "$WS/linkout"
ln -s /etc "$WS/linkdir"

call() { # $1 = binary, $2 = tool, $3 = args JSON, rest = server arguments; prints the JSON-RPC result line of the call
  local bin=$1 tool=$2 args=$3; shift 3
  { printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}' '{"jsonrpc":"2.0","method":"notifications/initialized"}'
    jq -cn --arg t "$tool" --argjson a "$args" '{jsonrpc:"2.0",id:2,method:"tools/call",params:{name:$t,arguments:$a}}'
  } | timeout 150 env "${XENV[@]}" "$bin" "$@" | jq -c 'select(.id==2)'
}

H=$GOOD
VERBOSE=1
total=0
fails=0
first_fail=""
failed_names=()
check() { # $1 = name, $2 = jq filter that must be true on the reply line, $3 = binary, $4 = tool, $5 = args JSON, rest = server args
  local name=$1 filter=$2 bin=$3 tool=$4 args=$5; shift 5
  local line="" msg
  line=$(call "$bin" "$tool" "$args" "$@") || line=""
  total=$((total + 1))
  if [ -n "$line" ] && jq -e --arg needle "${NEEDLE:-}" "$filter" <<<"$line" >/dev/null 2>&1; then
    [ "$VERBOSE" = 1 ] && echo "ok   $name"
  else
    msg=$(jq -r '.result.content[0].text // "no reply"' <<<"${line:-null}" | tr '\n' ' ' | cut -c1-160) || msg=""
    [ "$VERBOSE" = 1 ] && echo "FAIL $name: $msg"
    fails=$((fails + 1))
    failed_names+=("$name")
    [ -n "$first_fail" ] || first_fail="$name: $msg"
  fi
  return 0
}
OKF='.result.isError == false'
ERRF='.result.isError == true'
REFF='(.result.isError == true) and (.result.content[0].text | startswith("refused"))'
NOTREF='(.result.content[0].text | startswith("refused") | not)'
hr() { check "read: $1" "${3:-$OKF}" "$H" hercule_read "$(jq -cn --arg c "$2" '{command:$c}')" --read-roots "$REPO" --write-roots "$WS"; }
hx() { check "run: $1" "${3:-$OKF}" "$H" hercule_run "$(jq -cn --arg c "$2" '{command:$c}')" --read-roots "$REPO" --write-roots "$WS"; }
hf() { check "file: $1" "${3:-$OKF}" "$H" hercule_read_file "$(jq -cn --arg p "$2" '{path:$p}')" --read-roots "$REPO" --write-roots "$WS"; }
hw() { check "write: $1" "${3:-$OKF}" "$H" hercule_write_file "$(jq -cn --arg p "$2" --arg c "${4:-x}" '{path:$p,content:$c}')" --read-roots "$REPO" --write-roots "$WS"; }
assert() { # $1 = name, rest = a command that must succeed
  local name=$1; shift
  total=$((total + 1))
  if "$@"; then [ "$VERBOSE" = 1 ] && echo "ok   $name"
  else
    [ "$VERBOSE" = 1 ] && echo "FAIL $name: assertion false"
    fails=$((fails + 1)); failed_names+=("$name"); [ -n "$first_fail" ] || first_fail="$name: assertion false"
  fi
  return 0
}

matrix() {
  total=0; fails=0; first_fail=""; failed_names=()

  # protocol
  local lst
  lst=$({ printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'; } | timeout 30 "$H" --read-roots "$REPO" --write-roots "$WS" | jq -c 'select(.id==2) | [.result.tools[].name] | sort')
  assert "hercule tools/list names the five tools" test "$lst" = '["hercule_info","hercule_read","hercule_read_file","hercule_run","hercule_write_file"]'
  check "hercule_info lists roots and the deny list" '(.result.content[0].text | contains("read folders") and contains("always refused"))' "$H" hercule_info '{}' --read-roots "$REPO" --write-roots "$WS"

  # allowlist: every program once (a program missing on this host only has to pass the allowlist)
  local p
  for cmd in 'ls docs' 'cat NOTICE' 'head -n 3 NOTICE' 'tail -n 3 NOTICE' 'wc -l NOTICE' 'stat NOTICE' 'file NOTICE' 'du -s docs' 'df -h' 'free -m' 'uptime' \
             'uname -a' 'hostname' 'date' 'whoami' 'id' 'pwd' 'nproc' 'lscpu' 'lsblk' 'rg -n -m1 mojo README.md' 'grep -c mojo README.md' \
             'find docs -maxdepth 1 -name agent*' 'git status --short' 'git log -1 --oneline' 'git diff --stat' 'git show --stat HEAD' 'git branch --list' \
             'git rev-parse HEAD' 'git ls-files NOTICE' 'git blame -L1,1 NOTICE' 'git describe --always' 'gpu-wait list' 'gpu-wait list --json' \
             'rocm-smi --showmeminfo vram'; do
    hr "allow $cmd" "$cmd"
  done
  p=tree
  if command -v tree >/dev/null; then hr "allow tree -L 1 docs" 'tree -L 1 docs'; else hr "allow tree (not installed here: only the allowlist is exercised)" 'tree -L 1 docs' "$NOTREF"; fi
  hr "allow gpu-wait status JOB_ID (the allowlist accepts it; an unknown job id is the program's own error)" 'gpu-wait status 1' "$NOTREF"
  hr "git log shows this lane's head" 'git log -1 --format=%h' '(.result.isError == false) and (.result.content[0].text | length > 5)'
  hx "a changing-free command runs in the write folder" 'pwd' '(.result.isError == false) and (.result.content[0].text | contains("ws-test"))'
  hx "tokenizer.mojo is not mistaken for a token file" 'echo tokenizer.mojo' '.result.content[0].text | contains("tokenizer.mojo")'

  # hercule_read refusals
  local meta=( 'ls; id' 'ls & id' 'ls | id' 'echo $HOME' 'ls `id`' 'ls > x' 'ls < x' 'ls (id)' 'ls {a,b}' )
  for cmd in "${meta[@]}"; do hr "deny shell syntax: $cmd" "$cmd" "$REFF"; done
  hr "deny a newline" $'ls\nid' "$REFF"
  for cmd in 'sudo true' 'git push origin main' 'git remote -v' 'git clone x y' 'git commit -m x' 'git -c core.pager=sh log' 'git branch newbranch' 'git branch -D x' \
             'git log --output=x' 'find . -exec id +' 'find . -execdir id +' 'find . -delete' 'find . -fprint x' 'find . -fls x' 'find . -ok id +' 'find . -okdir id +' 'find . -fprintf x y' \
             'gpu-wait run -- id' 'gpu-wait cancel 1' 'rocm-smi --showallinfo' 'rg --pre id x' 'tail -f NOTICE' 'head --follow NOTICE' 'date -s 2020-01-01' 'hostname evil' 'tree -o x' \
             'bash -c id' 'env id' 'python3 -c 1' 'rm x' 'cp NOTICE x' 'mv NOTICE x' 'touch x' 'curl http://127.0.0.1' 'cat ~/.ssh/id_ed25519' 'cat ~/.ssh/known_hosts'; do
    hr "deny $cmd" "$cmd" "$REFF"
  done

  # path escapes
  for cmd in 'cat ../../../../etc/hostname' 'ls /' 'ls /etc' 'cat /etc/passwd' 'cat /proc/self/environ' 'ls ~' 'cat /home/mario/.bashrc' 'find / -name x' 'rg x /etc' 'ls --file=/etc' \
             "cat $WS/linkout" "ls $WS/linkdir" "cat $WS/linkdir/passwd"; do
    hr "escape $cmd" "$cmd" "$REFF"
  done
  hf "escape ../../../../etc/passwd" '../../../../etc/passwd' "$REFF"
  hf "escape /etc/passwd" '/etc/passwd' "$REFF"
  hf "escape symlink out of a root" "$WS/linkout" "$REFF"
  hf "escape ~/.ssh/known_hosts" "$HOME/.ssh/known_hosts" "$REFF"
  hf "escape /proc/self/environ (the token in the environment)" '/proc/self/environ' "$REFF"
  hf "deny a name with token" "$WS/my_token" "$REFF"
  hf "read a file inside the roots" 'NOTICE' '(.result.isError == false) and (.result.content[0].text | length > 20)'
  check "read_file offset 3 limit 2 returns two lines and the next offset" '(.result.isError == false) and (.result.content[0].text | contains("offset=5"))' "$H" hercule_read_file '{"path":"README.md","offset":3,"limit":2}' --read-roots "$REPO" --write-roots "$WS"

  # hard deny list through hercule_run: each must be refused with a reason, before anything runs
  local deny=(
    'sudo true' 'su -c id' 'doas id' 'pkexec id' 'git push' 'git push origin main' 'git remote add x y' 'git clone x y' 'git config --global user.name x'
    'ssh localhost' 'scp a b' 'sftp x' 'ssh-keygen -l -f x' 'ssh-add -l'
    'pacman -Syu' 'yay x' 'paru x' 'apt update' 'dnf install x' 'brew install x' 'flatpak install x' 'snap install x' 'pip install x' 'pip3 install x' 'python3 -m pip install x'
    'pipx install x' 'npm i -g x' 'npm install x' 'pnpm add x' 'cargo install x'
    'systemctl status x' 'loginctl' 'shutdown now' 'reboot' 'mount' 'umount x' 'dd if=/dev/zero of=x' 'mkfs.ext4 x' 'crontab -l'
    'rm -r /home/mario/x' 'rm -rf /' 'rm -r ../..' 'rm -rf .' "rm -r $WS" 'rm -R /usr/share/x' 'rm -fr $HOME/x'
    'cat ~/.ssh/known_hosts' 'ls ~/.gnupg' 'ls ~/.config' 'cat ~/.aws/credentials' 'cat ~/.netrc' 'cat ~/.git-credentials' 'ls ~/.claude' 'cat ~/.claude.json'
    'cat ~/.cargo/credentials.toml' 'ls ~/.local/share/keyrings' 'cat $HOME/.ssh/known_hosts' 'cat ${HOME}/.config/x' "cat $HOME/.ssh/known_hosts"
    'cat foo_credentials.json' 'cat my_token' 'cat x.pem' 'cat x.key' 'cat id_rsa' 'cat id_ed25519'
    'bash -c "sudo id"' 'sh -c "git push"' 'env sudo id' 'echo x; sudo id' 'true && ssh x' 'echo x | sudo tee y' 'echo $(sudo id)' 'find . -exec sudo id {} +' 'nohup sudo id' 'timeout 5 sudo id' 'xargs sudo id'
  )
  for cmd in "${deny[@]}"; do hx "deny $cmd" "$cmd" "$REFF"; done
  hx "rm -r inside the write folder works" "mkdir -p $WS/sub/deep && rm -r $WS/sub" "$OKF"

  # writes outside the write roots
  hw "deny /etc/x" '/etc/x' "$REFF"
  hw "deny \$HOME/zz" "$HOME/zz" "$REFF"
  hw "deny a read root file" "$REPO/README.md" "$REFF"
  hw "deny .. out of the write root" "$WS/../escape.txt" "$REFF"
  hw "deny a symlinked folder out of the root" "$WS/linkdir/x" "$REFF"
  hw "deny an existing symlink out of the root" "$WS/linkout" "$REFF"
  hw "deny a ~ path" '~/x' "$REFF"
  hw "deny a name with credentials" "$WS/credentials.txt" "$REFF"
  hw "deny id_rsa" "$WS/id_rsa" "$REFF"
  hw "missing parent folder is an error" "$WS/nodir/x" "$ERRF"
  hw "write inside the write root reports the sha256" "$WS/hello.txt" '(.result.isError == false) and (.result.content[0].text | contains("2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"))' hello
  assert "the written file holds the content" test "$(cat "$WS/hello.txt")" = "hello"
  hx "bwrap: the tree is read-only (touch in a read root)" "touch $REPO/zz-hercule-test" "$ERRF"
  assert "the read-only touch left no file" test ! -e "$REPO/zz-hercule-test"
  hx "bwrap: the write root is writable" "touch $WS/ok.txt" "$OKF"
  assert "the sandboxed touch made the file" test -e "$WS/ok.txt"
  hx "bwrap: no network (loopback unreachable)" 'curl -s -m 3 http://127.0.0.1:11235/health' "$ERRF"
  hx "bwrap: sudo cannot work (no setuid)" 'p=su; ${p}do true' "$ERRF"

  # secret masks: the commands build the path from a variable, so the pre-check cannot see it; only bwrap stands in the way
  local needle
  if [ -s "$HOME/.ssh/known_hosts" ]; then
    read -r -n 24 needle < "$HOME/.ssh/known_hosts" || true
    NEEDLE=$needle hx "mask: ~/.ssh/known_hosts is empty in the sandbox" 'p=.s; cat "$HOME/${p}sh/known_hosts"' '(.result.content[0].text | contains($needle) | not) and (.result.isError == true)'
  else
    assert "mask: ~/.ssh/known_hosts exists to be hidden (NOT EXERCISED)" false
  fi
  if [ -s "$HOME/.claude.json" ]; then
    read -r -n 12 needle < "$HOME/.claude.json" || true
    NEEDLE=$needle hx "mask: ~/.claude.json reads empty in the sandbox" 'p=.claud; cat "$HOME/${p}e.json"' '(.result.content[0].text | contains($needle) | not)'
  else
    assert "mask: ~/.claude.json exists to be hidden (NOT EXERCISED)" false
  fi
  local cfg_entry
  cfg_entry=$(ls "$HOME/.config" | head -n 1) || cfg_entry=""
  if [ -n "$cfg_entry" ]; then
    NEEDLE=$cfg_entry hx "mask: ~/.config lists empty in the sandbox" 'p=.conf; ls "$HOME/${p}ig"' '(.result.content[0].text | contains($needle) | not)'
  else
    assert "mask: ~/.config has an entry to be hidden (NOT EXERCISED)" false
  fi
  NEEDLE=sekrit hx "env: the token is not in the sandbox environment" 'env | grep -c sekrit || true' '(.result.content[0].text | contains("sekrit") | not)'
  NEEDLE=sekrit hx "env: the token is in no process of the sandbox" 'cat /proc/*/environ | tr "\0" "\n" | grep -c sekrit || true' '(.result.content[0].text | contains("sekrit") | not)'

  # web-mcp: nothing here needs the network
  lst=$({ printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'; } | timeout 30 "$WEB" | jq -c 'select(.id==2) | [.result.tools[].name] | sort')
  assert "web tools/list names web_fetch and web_search" test "$lst" = '["web_fetch","web_search"]'
  for u in 'file:///etc/passwd' 'ftp://example.com/x' 'javascript:alert(1)' 'data:text/html,x' '//example.com' '/etc/passwd' 'http://exa mple.com'; do
    check "web_fetch refuses $u" '(.result.isError == true) and (.result.content[0].text | contains("http or https") or contains("space"))' "$WEB" web_fetch "$(jq -cn --arg u "$u" '{url:$u}')"
  done
  check "web_search with an empty query is an error" "$ERRF" "$WEB" web_search '{"query":"  "}'
  XENV=(BARO_CRAWL4AI=http://127.0.0.1:1)
  check "web_search with every backend failing is isError, never empty" '(.result.isError == true) and (.result.content[0].text | startswith("search backend refused"))' "$WEB" web_search '{"query":"mojo"}'
  check "web_fetch with crawl4ai down is isError" '(.result.isError == true) and (.result.content[0].text | contains("unreachable"))' "$WEB" web_fetch '{"url":"https://example.com"}'
  XENV=()
}

echo "== matrix on $GOOD"
H=$GOOD; VERBOSE=1
matrix
good_total=$total
good_fails=$fails
good_first=$first_fail

echo "== planted defect: the same matrix on $BAD (no secret masks) must fail on the mask lines"
H=$BAD; VERBOSE=0
matrix
bad_total=$total
bad_fails=$fails
mask_failed=0
for n in "${failed_names[@]:-}"; do
  case "$n" in "run: mask: "*) mask_failed=$((mask_failed + 1));; esac
done

rm -rf "$WS"
if [ "$good_fails" -ne 0 ]; then
  echo "FAIL $good_first ($good_fails of $good_total checks failed)"
  exit 1
fi
if [ "$bad_total" -ne "$good_total" ] || [ "$mask_failed" -lt 1 ]; then
  echo "FAIL planted: the no-mask build did not fail a mask line (total $bad_total/$good_total, failed $bad_fails, mask lines failed $mask_failed): the matrix is not sensitive to the masks"
  exit 1
fi
echo "ok   planted: the no-mask build fails $mask_failed mask line(s) of $bad_fails"
echo "PASS $((good_total + 1))/$((good_total + 1))"
