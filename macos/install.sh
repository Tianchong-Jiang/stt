#!/bin/bash
# One-command macOS setup for gemini-stt. Idempotent: re-run it after pulling or to change options.
#
#   macos/install.sh bridge --project DIR [options]   on the Mac that holds the API key and the project
#   macos/install.sh client [--remote HOST] [options] on the Mac you dictate on (may be the same Mac)
#   macos/install.sh check  [--port N]                smoke test from the client side
#
# bridge options:
#   --project DIR      project used as context (--repo and --cwd); required
#   --port N           bridge port on 127.0.0.1 (default 8765)
#   --tier T           priority (default) | standard | flex; keys without Priority access need standard
#   --models LIST      comma-separated Gemini models, first preferred (default: the repo default)
#   --no-shell-history do not send shell history as context (recommended if it may contain secrets)
# client options:
#   --remote HOST      the bridge runs on HOST (ssh alias, key-based login): installs an ssh tunnel LaunchAgent,
#                      copies the token from HOST and makes gemini-stt-vocab call HOST
#   --remote-repo DIR  repo path on HOST, relative to its home (default: same as this repo's path relative to ~)
#   --port N           must match the bridge (default 8765)
#   --no-ocr           skip building the Vision OCR helper
#   --no-hotkeys       install the module but do not touch ~/.hammerspoon/init.lua
#
# Never prints the Gemini key or the bridge token.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
LA="$HOME/Library/LaunchAgents"
BRIDGE_LABEL="com.gemini-stt.bridge"
TUNNEL_LABEL="com.gemini-stt.tunnel"
BIN="$HOME/.local/bin"
CONF="$HOME/.config/gemini-stt"

info() { printf '\033[1m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[33mwarning:\033[0m %s\n' "$*" >&2; }
die() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }
xml() { sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' <<<"$1"; }

load_agent() {  # label plist: (re)load a LaunchAgent
  launchctl bootout "gui/$(id -u)/$1" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$2"
}

[[ "$(uname -s)" == Darwin ]] || die "this script is for macOS; on Linux see SETUP_FOR_AGENTS.md"
MODE="${1:-}"; shift || true
PORT=8765 PROJECT="" TIER="" MODELS="" NO_HISTORY=0 REMOTE="" REMOTE_REPO="" OCR=1 HOTKEYS=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) PROJECT="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --tier) TIER="$2"; shift 2 ;;
    --models) MODELS="$2"; shift 2 ;;
    --no-shell-history) NO_HISTORY=1; shift ;;
    --remote) REMOTE="$2"; shift 2 ;;
    --remote-repo) REMOTE_REPO="$2"; shift 2 ;;
    --no-ocr) OCR=0; shift ;;
    --no-hotkeys) HOTKEYS=0; shift ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) die "unknown option: $1 (see --help)" ;;
  esac
done
[[ "$PORT" =~ ^[0-9]+$ ]] || die "--port must be a number"

port_owner() { { lsof -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true; } | awk 'NR==2 {print $1" (pid "$2")"}'; }

bridge() {
  [[ -n "$PROJECT" ]] || die "bridge needs --project DIR"
  PROJECT="$(cd "$PROJECT" && pwd)" || die "no such directory: $PROJECT"
  command -v uv >/dev/null || die "uv is missing: curl -LsSf https://astral.sh/uv/install.sh | sh"

  info "Installing Python environment ($REPO/.venv)"
  (cd "$REPO" && uv sync --locked -q)

  local key="$REPO/.gemini_api_key"
  if [[ ! -s "$key" ]]; then
    [[ -t 0 ]] || die "missing $key; create it with: read -rs K && (umask 077; printf '%s\\n' \"\$K\" > $key); unset K"
    read -rsp "Paste your Gemini API key (input hidden): " K; echo
    [[ -n "$K" ]] || die "empty key"
    (umask 077; printf '%s\n' "$K" > "$key"); unset K
  fi
  chmod 600 "$key"

  local owner; owner="$(port_owner)"
  if [[ -n "$owner" && "$owner" != python* ]]; then
    die "port $PORT is used by $owner; pick another with --port"
  fi

  local hist_env="" tier_env="" args=""
  if [[ $NO_HISTORY == 1 ]]; then
    mkdir -p "$CONF" && : > "$CONF/empty_history"
    hist_env="<key>HISTFILE</key><string>$(xml "$CONF/empty_history")</string>"
  fi
  if [[ -n "$TIER" ]]; then
    tier_env="<key>STT_SERVICE_TIER</key><string>$(xml "$TIER")</string>"
    [[ "$TIER" == priority ]] || tier_env+="<key>STT_READ_TIMEOUT</key><string>12</string>"
  fi
  [[ -z "$MODELS" ]] || args="<string>--gemini-model</string><string>$(xml "$MODELS")</string>"
  mkdir -p "$LA" "$HOME/Library/Logs" "$HOME/.local/state/gemini-stt"
  touch "$REPO/vocab.txt"

  info "Writing $LA/$BRIDGE_LABEL.plist (port $PORT, project $PROJECT)"
  cat > "$LA/$BRIDGE_LABEL.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$BRIDGE_LABEL</string>
  <key>ProgramArguments</key><array>
    <string>$(xml "$REPO/.venv/bin/gemini-stt-bridge")</string>
    <string>--repo</string><string>$(xml "$PROJECT")</string>
    <string>--cwd</string><string>$(xml "$PROJECT")</string>
    <string>--port</string><string>$PORT</string>
    <string>--usage-log</string><string>$(xml "$HOME/.local/state/gemini-stt/usage.jsonl")</string>
    $args
  </array>
  <key>EnvironmentVariables</key><dict>
    <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>STT_TOTAL_DEADLINE</key><string>45</string>
    <key>STT_VOCAB_FILE</key><string>$(xml "$REPO/vocab.txt")</string>
    $tier_env
    $hist_env
  </dict>
  <key>WorkingDirectory</key><string>$(xml "$REPO")</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>StandardOutPath</key><string>$(xml "$HOME/Library/Logs/gemini-stt-bridge.log")</string>
  <key>StandardErrorPath</key><string>$(xml "$HOME/Library/Logs/gemini-stt-bridge.log")</string>
</dict></plist>
EOF
  plutil -lint -s "$LA/$BRIDGE_LABEL.plist"
  load_agent "$BRIDGE_LABEL" "$LA/$BRIDGE_LABEL.plist"

  mkdir -p "$BIN"
  cat > "$BIN/gemini-stt-vocab" <<EOF
#!/bin/sh
# Edits the vocabulary of the bridge in $REPO (written by macos/install.sh bridge).
STT_VOCAB_FILE="$REPO/vocab.txt" exec "$REPO/.venv/bin/gemini-stt-vocab" "\$@"
EOF
  chmod 755 "$BIN/gemini-stt-vocab"

  info "Waiting for the bridge on 127.0.0.1:$PORT"
  local token="$REPO/.stt_bridge_token" code=""
  for _ in $(seq 1 30); do
    if [[ -s "$token" ]]; then
      code="$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $(cat "$token")" \
        "http://127.0.0.1:$PORT/v1/models" || true)"
      [[ "$code" == 200 ]] && break
    fi
    sleep 1
  done
  [[ "$code" == 200 ]] || die "bridge did not come up; see ~/Library/Logs/gemini-stt-bridge.log"
  info "Bridge is up. Vocabulary: $BIN/gemini-stt-vocab add TERM"
  if [[ -z "$TIER" ]]; then
    echo "    If the log shows 'priority is required', re-run with --tier standard."
  fi
  echo "    Next, on the Mac you dictate on: macos/install.sh client$([[ "$PORT" == 8765 ]] || echo " --port $PORT") [--remote THIS_HOST]"
}

write_init_block() {
  local init="$HOME/.hammerspoon/init.lua" begin="-- >>> gemini-stt (managed by macos/install.sh) >>>"
  local end="-- <<< gemini-stt <<<"
  touch "$init"
  cp "$init" "$init.bak-$(date +%Y%m%d-%H%M%S)"
  local block
  block="$(cat <<EOF
$begin
require("hs.ipc")   -- lets agents use the \`hs\` CLI
stt = require("gemini_stt")
stt.config.url = "http://127.0.0.1:$PORT/v1/audio/transcriptions"
stt.bind("f2", "toggle")   -- press to start, press again to finish
stt.bind("f3", "hold")     -- hold to talk, release to finish
hs.hotkey.bind({ "shift" }, "f2", function() stt.retry() end)                -- re-send the last recording
hs.hotkey.bind({ "alt" }, "f2", function() stt.addSelectionToVocab() end)    -- teach it the selected term
hs.hotkey.bind({ "ctrl" }, "f2", function() stt.chooseTranscript() end)     -- search/paste past transcripts
$end
EOF
)"
  INIT_BLOCK="$block" BEGIN="$begin" END="$end" /usr/bin/python3 - "$init" <<'PY'
import os, re, sys
path, block = sys.argv[1], os.environ["INIT_BLOCK"]
text = open(path, encoding="utf-8").read()
pattern = re.compile(re.escape(os.environ["BEGIN"]) + r".*?" + re.escape(os.environ["END"]), re.S)
if pattern.search(text):
    text = pattern.sub(lambda _: block, text)
else:
    if re.search(r'require\(\s*["\']gemini_stt["\']\s*\)', text):
        print("warning: init.lua already requires gemini_stt outside the managed block; check for duplicate hotkeys",
              file=sys.stderr)
    text = (text.rstrip("\n") + "\n\n" if text.strip() else "") + block + "\n"
open(path, "w", encoding="utf-8").write(text)
PY
}

client() {
  command -v brew >/dev/null || die "Homebrew is missing: https://brew.sh"
  command -v rec >/dev/null && command -v sox >/dev/null || { info "brew install sox"; brew install sox; }
  [[ -d /Applications/Hammerspoon.app ]] || { info "brew install --cask hammerspoon"; brew install --cask hammerspoon; }

  info "Installing the Hammerspoon module"
  mkdir -p "$HOME/.hammerspoon" "$BIN" "$CONF"
  cp "$REPO/macos/gemini_stt.lua" "$HOME/.hammerspoon/gemini_stt.lua"
  [[ $HOTKEYS == 0 ]] || write_init_block

  if [[ -n "$REMOTE" ]]; then
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" true \
      || die "key-based ssh to $REMOTE failed; fix ssh first (ssh $REMOTE must work without a prompt)"
    local rrepo="${REMOTE_REPO:-${REPO#"$HOME"/}}"
    info "Copying the bridge token from $REMOTE:$rrepo"
    (umask 077; scp -q "$REMOTE:$rrepo/.stt_bridge_token" "$CONF/token") \
      || die "no token on $REMOTE:$rrepo; run macos/install.sh bridge there first (or pass --remote-repo)"
    chmod 600 "$CONF/token"
    local owner; owner="$(port_owner)"
    if [[ -n "$owner" && "$owner" != ssh* ]]; then die "local port $PORT is used by $owner; pick another with --port"; fi
    info "Writing $LA/$TUNNEL_LABEL.plist (127.0.0.1:$PORT -> $REMOTE)"
    mkdir -p "$LA" "$HOME/Library/Logs"
    cat > "$LA/$TUNNEL_LABEL.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$TUNNEL_LABEL</string>
  <key>ProgramArguments</key><array>
    <string>/usr/bin/ssh</string><string>-N</string>
    <string>-o</string><string>ExitOnForwardFailure=yes</string>
    <string>-o</string><string>BatchMode=yes</string>
    <string>-o</string><string>ServerAliveInterval=15</string>
    <string>-o</string><string>ServerAliveCountMax=3</string>
    <string>-L</string><string>127.0.0.1:$PORT:127.0.0.1:$PORT</string>
    <string>$(xml "$REMOTE")</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardErrorPath</key><string>$(xml "$HOME/Library/Logs/gemini-stt-tunnel.log")</string>
</dict></plist>
EOF
    plutil -lint -s "$LA/$TUNNEL_LABEL.plist"
    load_agent "$TUNNEL_LABEL" "$LA/$TUNNEL_LABEL.plist"
    for _ in $(seq 1 15); do nc -z 127.0.0.1 "$PORT" 2>/dev/null && break; sleep 1; done
    cat > "$BIN/gemini-stt-vocab" <<EOF
#!/bin/sh
# Edits the vocabulary of the bridge on $REMOTE (written by macos/install.sh client --remote).
exec ssh -o BatchMode=yes $(printf '%q' "$REMOTE") "\\\$HOME/.local/bin/gemini-stt-vocab\$(printf ' %q' "\$@")"
EOF
    chmod 755 "$BIN/gemini-stt-vocab"
  else
    [[ -s "$REPO/.stt_bridge_token" ]] || die "no local bridge; run macos/install.sh bridge first, or pass --remote HOST"
    (umask 077; cp "$REPO/.stt_bridge_token" "$CONF/token"); chmod 600 "$CONF/token"
  fi

  if [[ $OCR == 1 ]]; then
    if command -v swiftc >/dev/null; then
      info "Building the OCR helper ($BIN/stt-screen-ocr)"
      swiftc -O "$REPO/macos/stt_screen_ocr.swift" -o "$BIN/stt-screen-ocr" 2>/dev/null \
        || warn "OCR helper did not build (optional; screen context still works in browsers and cmux)"
    else
      warn "swiftc missing (xcode-select --install); skipping the optional OCR helper"
    fi
  fi

  info "Reloading Hammerspoon"
  if [[ -n "${STT_INSTALL_NO_RELOAD:-}" ]]; then :
  elif pgrep -xq Hammerspoon; then
    if command -v hs >/dev/null; then
      hs -t 5 -c 'hs.timer.doAfter(0.2, hs.reload)' >/dev/null 2>&1 || true
    else
      osascript -e 'tell application "Hammerspoon" to execute lua code "hs.reload()"' >/dev/null 2>&1 \
        || echo "    Reload it from the menu bar icon > Reload Config"
    fi
  else
    open -a Hammerspoon
  fi

  check || true
  cat <<EOF

Grant these in System Settings > Privacy & Security, then use Hammerspoon's menu > Reload Config:
  - Accessibility: Hammerspoon      (hotkeys, Cmd+V paste)
  - Microphone: Hammerspoon         (prompted on the first recording)
  - Screen Recording: Hammerspoon   (optional: OCR screen context)
  - Automation: allow Hammerspoon to control Arc/Chrome when asked (Chrome also needs
    View > Developer > Allow JavaScript from Apple Events)
To get the \`hs\` CLI for agents, run hs.ipc.cliInstall() once in the Hammerspoon console.
Then press F2, speak, press F2 again. Shift+F2 re-transcribes the last recording; Ctrl+F2 searches past
transcripts (Enter pastes, Cmd+Enter copies); Option+F2 adds the selected term to the vocabulary.
Recordings and transcripts are kept in ~/.local/share/gemini-stt/history/.
EOF
}

check() {
  local token="$CONF/token" ok=1
  [[ -s "$token" ]] || { warn "missing $token"; return 1; }
  local code
  code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 -H "Authorization: Bearer $(cat "$token")" \
    "http://127.0.0.1:$PORT/v1/models" || true)"
  if [[ "$code" == 200 ]]; then info "bridge reachable on 127.0.0.1:$PORT"
  else warn "bridge not reachable on 127.0.0.1:$PORT (HTTP ${code:-none}); tunnel log: ~/Library/Logs/gemini-stt-tunnel.log"; ok=0; fi
  if [[ $ok == 1 ]]; then
    local wav="${TMPDIR:-/tmp/}gemini-stt-check.wav"
    /usr/bin/say -o "$wav" --data-format=LEI16@16000 "open the readme file"
    local out
    out="$(curl -s --max-time 60 -H "Authorization: Bearer $(cat "$token")" -F model=gemini-stt \
      -F "file=@$wav;type=audio/wav" "http://127.0.0.1:$PORT/v1/audio/transcriptions" || true)"
    rm -f "$wav"
    if [[ "$out" == *'"text"'* ]]; then info "round trip ok: $out"; else warn "transcription failed: ${out:0:300}"; ok=0; fi
  fi
  if command -v gemini-stt-vocab >/dev/null || [[ -x "$BIN/gemini-stt-vocab" ]]; then
    "$BIN/gemini-stt-vocab" list >/dev/null 2>&1 && info "vocabulary command ok" || warn "gemini-stt-vocab failed"
  fi
  [[ $ok == 1 ]]
}

case "$MODE" in
  bridge) bridge ;;
  client) client ;;
  check) check ;;
  *) sed -n '2,24p' "$0"; exit 2 ;;
esac
