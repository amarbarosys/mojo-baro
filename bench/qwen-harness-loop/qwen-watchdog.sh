#!/usr/bin/env bash
# qwen-watchdog.sh — keep champion Qwen dispatches from getting stuck.
#
# Timer-driven (systemd user, 2 min). Rules:
# - Serve UP (health ok): record state; if busy continuously over 13 min, write WARN marker (never kill a serve owned by another pane).
# - Serve DOWN + demand signal (live qwen_ask client, or out*.json touched 
#   in last 15 min under known lane workdirs, or gpu-wait queue age over 3 min):
#   relaunch bounded champion serve via gpu-wait (1800s), detached.
# - Stuck client: qwen_ask.py process older than 17 min (all sanctioned calls
#   bound at 900s timeout) gets SIGTERM. Serve itself is never killed here.
# State: ~/.local/state/qwen-watchdog/{state,first_busy,warn.log,relaunch.log}
set -uo pipefail
STATE_DIR="$HOME/.local/state/qwen-watchdog"
mkdir -p "$STATE_DIR"
HEALTH_URL="http://127.0.0.1:8092/health"
Now="$(date +%s)"

# Stuck-client sweep (safe: only our own convention-violating clients).
for pid in $(pgrep -f "qwen_ask\.py" 2>/dev/null); do
  age=$(( Now - $(stat -c %Y "/proc/$pid" 2>/dev/null || echo "$Now") ))
  if [ "$age" -gt 1020 ]; then
    echo "$(date -Is) SIGTERM stuck qwen_ask pid=$pid age=$age" >> "$STATE_DIR/warn.log"
    kill "$pid" 2>/dev/null || true
  fi
done

# Lane-stall warn: herdr agents blocked over 10 min, once per episode.
if command -v herdr > /dev/null 2>&1; then
  herdr agent list 2>/dev/null | python3 -c 'import json,sys
try:
    d=json.load(sys.stdin)
    for a in d["result"]["agents"]:
        if a.get("agent_status") == "blocked":
            print(a.get("pane_id",""))
except Exception:
    pass' > "$STATE_DIR/blocked_now" || true
  for pane in $(cat "$STATE_DIR/blocked_now"); do
    [ -z "$pane" ] && continue
    since_file="$STATE_DIR/blocked_since_$pane"
    if [ ! -f "$since_file" ]; then
      echo "$Now" > "$since_file"
    else
      blocked_age=$(( Now - $(cat "$since_file") ))
      if [ "$blocked_age" -gt 600 ] && [ ! -f "$since_file.warned" ]; then
        echo "$(date -Is) WARN lane pane $pane blocked ${blocked_age}s (needs coordinator/user input)" >> "$STATE_DIR/warn.log"
        touch "$since_file.warned"
      fi
    fi
  done
  for f in "$STATE_DIR"/blocked_since_*; do
    [ -e "$f" ] || continue
    p="${f##*blocked_since_}"
    grep -qx "$p" "$STATE_DIR/blocked_now" || rm -f "$f" "$f.warned"
  done
fi

resp="$(curl -s -m 3 "$HEALTH_URL" 2>/dev/null || true)"
state="$(printf %s "$resp" | python3 -c 'import json,sys
try:
    print(json.load(sys.stdin).get("engine_state",""))
except Exception:
    print("")' 2>/dev/null)"

if [ -n "$state" ]; then
  echo "$state" > "$STATE_DIR/state"
  if [ "$state" = "busy" ]; then
    if [ ! -f "$STATE_DIR/first_busy" ]; then
      echo "$Now" > "$STATE_DIR/first_busy"
    else
      busy_age=$(( Now - $(cat "$STATE_DIR/first_busy") ))
      if [ "$busy_age" -gt 780 ]; then
        echo "$(date -Is) WARN serve busy continuously ${busy_age}s (no kill: may be another pane long generation)" >> "$STATE_DIR/warn.log"
      fi
    fi
  else
    rm -f "$STATE_DIR/first_busy" "$STATE_DIR/relaunch_warned"
  fi
  exit 0
fi
rm -f "$STATE_DIR/first_busy"
echo "down" > "$STATE_DIR/state"

# Demand signals before spending VRAM on a relaunch.
demand=0
pgrep -qf "qwen_ask\.py" && demand=1
if [ "$demand" = "0" ]; then
  recent="$(find /home/mario/Projects/hardware/AB-Android/.work /home/mario/Projects/science/trading-engine/.work /home/mario/Projects/web-apps/amarbaroHQ/.work -name "out*.json" -mmin -15 2>/dev/null | head -1)"
  [ -n "$recent" ] && demand=1
fi
if [ "$demand" = "0" ]; then
  queued="$(gpu-wait list 2>/dev/null | grep -c "waiting")"
  [ "${queued:-0}" != "0" ] && demand=1
fi
if [ "$demand" = "0" ]; then
  exit 0
fi

# Failed-relaunch warn: relaunched 3-15 min ago and still down.
if [ -f "$STATE_DIR/last_relaunch" ]; then
  rel_age=$(( Now - $(cat "$STATE_DIR/last_relaunch") ))
  if [ "$rel_age" -gt 180 ] && [ "$rel_age" -lt 900 ] && [ ! -f "$STATE_DIR/relaunch_warned" ]; then
    echo "$(date -Is) WARN relaunch ${rel_age}s ago did not restore serve (demand present)" >> "$STATE_DIR/warn.log"
    touch "$STATE_DIR/relaunch_warned"
  fi
fi
# Cooldown: do not relaunch more than once per 10 min (failed starts loop guard).
if [ -f "$STATE_DIR/last_relaunch" ]; then
  last_rel=$(( Now - $(cat "$STATE_DIR/last_relaunch") ))
  if [ "$last_rel" -lt 600 ]; then
    echo "$(date -Is) DOWN demand=1 but cooldown ${last_rel}s, skip relaunch" >> "$STATE_DIR/relaunch.log"
    exit 0
  fi
fi
echo "$Now" > "$STATE_DIR/last_relaunch"
echo "$(date -Is) relaunching champion serve (demand signals present)" >> "$STATE_DIR/relaunch.log"
cd /home/mario/Projects/mojo/mojo-baro || exit 1
setsid nohup gpu-wait run --timeout 1800 --priority 10 -- env QWEN_MODE=shortctx bash bench/qwen-harness-loop/serve_champion.sh >> "$STATE_DIR/relaunch.log" 2>&1 & 