# Setup guide for coding agents

This file is written for a coding agent (Claude Code, Gemini CLI or similar) that a user has asked to "set up speech-to-text from this repo". Follow it top to bottom. Steps marked **[human]** need the user in a browser or in System Settings: ask them to do it, wait, then verify. Everything else the agent can run.

Ground rules:

- **Never print, echo, log or commit the Gemini API key or the bridge token.** Read them inside commands only (`K=$(cat file)`), and never pass them as command-line arguments. Ask the user to paste the key into a hidden prompt (`read -rs`), not into the chat.
- Do not make purchases or billing changes on the user's behalf. Point them to the page and let them click.
- Use placeholders when you write config: `YOUR_USER`, `YOUR_PROJECT`, `your-remote-host`, `com.example.*`.

## 0. Fast path on macOS

If both machines are Macs (or it is one Mac), `macos/install.sh` does sections 2 and 4-6 for you. It is idempotent, so re-run it to change options or after `git pull`. It never prints the key or the token.

```bash
# on the Mac that holds the key and the project (asks for the key in a hidden prompt if .gemini_api_key is missing)
git clone https://github.com/Tianchong-Jiang/stt.git ~/workspace/stt && cd ~/workspace/stt
macos/install.sh bridge --project ~/workspace/YOUR_PROJECT --tier standard \
  --models gemini-4-hydrogen,gemini-3.8-flash,gemini-3.5-flash --no-shell-history

# on the Mac you dictate on: same Mac -> no --remote; other Mac -> the bridge host's ssh alias
git clone https://github.com/Tianchong-Jiang/stt.git ~/workspace/stt && cd ~/workspace/stt
macos/install.sh client --remote your-remote-host      # --remote-repo PATH if the clone is elsewhere on the host

macos/install.sh check                                 # bridge reachable + synthetic round trip + vocabulary
```

What it installs:

- **bridge**: `uv sync`, LaunchAgent `com.gemini-stt.bridge` (port 8765 unless `--port`; `STT_TOTAL_DEADLINE=45`, `STT_VOCAB_FILE=<repo>/vocab.txt`), and `~/.local/bin/gemini-stt-vocab`.
- **client**: `brew install sox` and Hammerspoon if they are missing, `~/.hammerspoon/gemini_stt.lua`, a managed block in `~/.hammerspoon/init.lua` with a backup of the old file (F2 toggle, F3 hold, Shift+F2 retry, Ctrl+F2 searchable transcript history, Option+F2 adds the selected text to the vocabulary), the token in `~/.config/gemini-stt/token`, and the OCR helper. With `--remote`, it also installs LaunchAgent `com.gemini-stt.tunnel` (ssh -L) and an ssh wrapper `~/.local/bin/gemini-stt-vocab`.

You still need section 3 (the key and billing) and the **[human]** permission grants in section 5. Drop `--tier standard` if the key has Priority access. The model list is our recommendation from a benchmark on real dictation (section 7); omit `--models` to use the repo default. On macOS, `macos/install.sh check` replaces section 6.

**Vocabulary for agents.** Agents can add a term with `~/.local/bin/gemini-stt-vocab add "TERM"` when they see the user's dictation mangle a name, path or identifier. It applies to the next request, with no restart. A good line for the project's AGENTS.md or CLAUDE.md:

> When my dictated text misspells a project name, identifier or person and you are sure of the right spelling, run `~/.local/bin/gemini-stt-vocab add "<correct spelling>"`.

## 1. Decide the topology

Ask the user two things:

1. Which machine should run the bridge? It holds the API key and the project used as context.
2. Where do they dictate? On Linux/X11 with F2, on macOS with the Hammerspoon client, or from a phone with Dictate Keyboard.

| Topology | Bridge runs on | Client | Extra pieces |
|---|---|---|---|
| A. Linux desktop | same machine | `gemini-stt-toggle` (F2, X11) | systemd user service |
| B. Mac, local | same Mac | `macos/gemini_stt.lua` | LaunchAgent for the bridge |
| C. Mac laptop + remote host | remote Mac or Linux box (where the code lives) | `macos/gemini_stt.lua` | LaunchAgent ssh tunnel on the laptop, service on the host |

The bridge always listens on `127.0.0.1`. For topology C, reach it through an ssh tunnel; never bind it to a public interface.

## 2. Check prerequisites

Run these on each machine and install whatever is missing.

```bash
# both
python3 --version            # need >= 3.10
command -v uv || echo "install uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
git --version

# Linux (bridge / F2 client)
command -v arecord || echo "sudo apt install alsa-utils"
python3 -c "import tkinter" || echo "sudo apt install python3-tk"      # F2 status window only
command -v xclip || echo "sudo apt install xclip"                      # F2 paste only
echo "$XDG_SESSION_TYPE"                                               # F2 mode needs x11

# macOS (client)
command -v brew || echo "install Homebrew from https://brew.sh"
command -v rec sox soxi || echo "brew install sox"                     # recording + OGG upload
ls /Applications/Hammerspoon.app >/dev/null 2>&1 || echo "brew install --cask hammerspoon"
command -v swiftc || echo "xcode-select --install"                     # optional OCR helper

# topology C: key-based ssh from the laptop must work without a prompt
ssh -o BatchMode=yes your-remote-host true && echo ssh-ok
```

Then install the project on the bridge machine:

```bash
git clone https://github.com/Tianchong-Jiang/stt.git ~/workspace/stt
cd ~/workspace/stt
uv sync --locked
uv run --locked python -m unittest        # no network, no microphone
```

On macOS, the `TranscriberSleepTest` tests are skipped because they need the Linux-only `time.CLOCK_BOOTTIME` (the Linux F2 client is the only user). Everything else should pass.

## 3. Get a Gemini API key **[human]**

1. **[human]** Open https://aistudio.google.com/apikey and sign in with the Google account that should pay.
2. **[human]** Click **Create API key** and pick (or create) a Google Cloud project. Copy the key; it starts with `AI` and is about 39 characters long.
3. **[human]** Paid tier is recommended: free-tier requests may be used to improve Google products and have low rate limits. In AI Studio, open **Billing** (https://aistudio.google.com/billing) and set up billing for the project. On a Prepay billing account, requests fail once the balance reaches $0, even if credits remain.
4. **Optional, for Google AI Pro / Ultra subscribers [human]:** these plans include monthly Google Cloud credits that can pay for the Gemini API. Credits start only after the user joins, and earlier months are not paid out.
   1. Join the Google Developer Program at https://developers.google.com/program with the subscribed account.
   2. Open the Benefits page of the developer profile (linked from the program page). On the Google Cloud credit card, select the billing account used by the API key's project.
   3. Tick **Always use this billing account**, then click **Apply**.
   4. Verify in Google Cloud Console > Billing > Credits that the credit is listed against that billing account.
   5. Keep the Prepay balance above $0. On Prepay accounts credits are consumed first, but they stop being consumed at a $0 balance, and requests then fail with HTTP 402.

   Amounts and rules change; see https://developers.google.com/profile/help/benefits.
5. Agent: have the user store the key without it ever appearing in the chat or the shell history:

   ```bash
   cd ~/workspace/stt
   read -rsp "Paste Gemini API key (hidden): " K && echo
   umask 077 && printf '%s\n' "$K" > .gemini_api_key && unset K
   chmod 600 .gemini_api_key && wc -c < .gemini_api_key      # ~40 bytes; do not cat it
   ```

   `.gemini_api_key` is git-ignored. Alternatively keep the key elsewhere with mode 600 and pass `--api-key-file`.

6. Find out whether the key gets Priority tier. Priority is the default and is rejected if not served:

   ```bash
   # macOS: synthesize a clip; Linux: espeak-ng -w /tmp/stt-test.wav "hello world", or arecord -d 3 -f S16_LE -r 16000 -c 1 /tmp/stt-test.wav
   say -o /tmp/stt-test.wav --data-format=LEI16@16000 "hello world"
   uv run --locked gemini-stt --audio /tmp/stt-test.wav --repo . --cwd .
   ```

   If the output says `priority is required`, the key has no Priority access. Use `STT_SERVICE_TIER=standard` and `STT_READ_TIMEOUT=12` everywhere below.

## 4. Run the bridge as a service

Pick the project the user mostly talks about as `--repo` and `--cwd`, then check the generated context:

```bash
uv run --locked gemini-stt --repo ~/workspace/YOUR_PROJECT --cwd ~/workspace/YOUR_PROJECT --prompt-dump | head -50
```

Review it with the user: shell history and file names are sent to Gemini. If the history contains secrets, set `HISTFILE=/dev/null` in the service environment.

**macOS host (topology B or C):** fill in `macos/launchd/com.example.gemini-stt-bridge.plist` (absolute paths; launchd does not expand `~`), then:

```bash
cp macos/launchd/com.example.gemini-stt-bridge.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.example.gemini-stt-bridge.plist
launchctl kickstart -k gui/$(id -u)/com.example.gemini-stt-bridge      # restart after changes
tail -f ~/Library/Logs/gemini-stt-bridge.log
```

**Linux host:** write a systemd user unit (`~/.config/systemd/user/gemini-stt-bridge.service`) with:

- `ExecStart=%h/workspace/stt/.venv/bin/gemini-stt-bridge --repo %h/workspace/YOUR_PROJECT --cwd %h/workspace/YOUR_PROJECT --usage-log %h/.local/state/gemini-stt/usage.jsonl`
- `Environment=STT_TOTAL_DEADLINE=45`, plus the tier variables if needed
- `Restart=on-failure`

Then run `systemctl --user daemon-reload && systemctl --user enable --now gemini-stt-bridge`. For the Linux F2 client, `stt_toggle.service` is the template.

The bridge creates `.stt_bridge_token` (mode 600) on first start. Clients need a copy of it:

```bash
# topology B (same Mac)
mkdir -p ~/.config/gemini-stt && (umask 077; cp ~/workspace/stt/.stt_bridge_token ~/.config/gemini-stt/token)
# topology C (run on the laptop)
mkdir -p ~/.config/gemini-stt && (umask 077; scp your-remote-host:workspace/stt/.stt_bridge_token ~/.config/gemini-stt/token)
```

**Topology C tunnel (laptop):** fill in `macos/launchd/com.example.stt-tunnel.plist`, then:

```bash
cp macos/launchd/com.example.stt-tunnel.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.example.stt-tunnel.plist
```

## 5. macOS client and permissions

```bash
cp macos/gemini_stt.lua ~/.hammerspoon/
mkdir -p ~/.local/bin && swiftc -O macos/stt_screen_ocr.swift -o ~/.local/bin/stt-screen-ocr   # optional OCR
```

Add to `~/.hammerspoon/init.lua` (create it if missing):

```lua
stt = require("gemini_stt")
stt.bind("f2", "toggle")
stt.bind("f3", "hold")
hs.hotkey.bind({ "shift" }, "f2", function() stt.retry() end)
```

**[human]** Grant permissions in System Settings > Privacy & Security, then reload Hammerspoon (menu bar icon > Reload Config):

- **Microphone**: enable Hammerspoon. If it is not listed, the first recording triggers the prompt.
- **Accessibility**: enable Hammerspoon. Hotkeys and the Cmd+V paste need it.
- **Screen & System Audio Recording**: enable Hammerspoon. Only the OCR fallback for screen context needs it.
- **Automation**: allow Hammerspoon to control Arc or Google Chrome when prompted. Chrome also needs View > Developer > Allow JavaScript from Apple Events.

The agent can check the state with the `hs` CLI. To install it, run `hs.ipc.cliInstall()` once in the Hammerspoon console.

```bash
hs -c 'return tostring(hs.accessibilityState()) .. " " .. tostring(hs.screenRecordingState())'
```

## 6. Smoke tests

```bash
T=$(cat ~/.config/gemini-stt/token)
# 1. bridge reachable (expects 200 and model gemini-stt)
curl -s -H "Authorization: Bearer $T" http://127.0.0.1:8765/v1/models
# 2. round trip with a synthetic clip, WAV and OGG, with a screen_context hint
say -o /tmp/stt-test.wav --data-format=LEI16@16000 "open the train policy script"
sox /tmp/stt-test.wav -C 0 /tmp/stt-test.ogg
for f in /tmp/stt-test.wav /tmp/stt-test.ogg; do
  curl -s -H "Authorization: Bearer $T" -F model=gemini-stt -F "file=@$f" \
    -F 'screen_context=train_policy.py' http://127.0.0.1:8765/v1/audio/transcriptions; echo
done
unset T
# 3. usage report (on the bridge host)
uv run --locked gemini-stt-usage --log ~/.local/state/gemini-stt/usage.jsonl
```

Finally, ask the user to press F2, say a sentence that contains a file name from the project, and press F2 again. The text should be pasted at the cursor.

## 7. Choosing models

The default list (`gemini_speech_to_terminal.DEFAULT_MODEL`) is a primary model plus a fallback. Newer models may be faster or more accurate, so benchmark on the user's own speech before you change anything:

```bash
# record 5-10 real clips with the client (they are kept in ~/.local/share/gemini-stt/history/)
for m in MODEL_A MODEL_B; do
  for f in ~/.local/share/gemini-stt/history/*.wav; do
    /usr/bin/time -p uv run --locked gemini-stt --model "$m" --audio "$f" --repo ~/workspace/YOUR_PROJECT --cwd ~/workspace/YOUR_PROJECT
  done
done
```

For reference, on 10 real English dictation clips with code terms (November 2026, Standard tier): `gemini-4-hydrogen` had 3.3% WER and a 2.7 s median latency with no filter blocks; `gemini-3.8-flash` had 5.1% WER but about 16% of requests were `Input blocked`; `gemini-3.5-flash` was faster (1.5 s) but had 26.9% WER.

Compare the transcripts against what was said, counting mangled identifiers, and the latency. Then set the bridge's `--gemini-model A,B`: the first model is preferred and the second is the fallback.

## 8. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Input blocked` in the bridge log | Gemini's safety filter rejected the audio for that model. The bridge switches to the next model at once. If it happens often, put a less affected model first. Blocked requests are not billed. |
| `priority is required` | The key has no Priority access: set `STT_SERVICE_TIER=standard` (and `STT_READ_TIMEOUT=12`). |
| HTTP 402 or 429 | Billing: Prepay balance at $0, credits not applied, or the spend cap was reached. **[human]** Check AI Studio > Billing. |
| Long clips are slow over the tunnel | Upload size dominates: make sure `sox` is installed so the client sends OGG (about 10x smaller). Check with `curl -o /dev/null -w '%{speed_upload}\n' ...`. |
| `could not bind 127.0.0.1:8765` / tunnel exits at once | The port is in use. Run `lsof -nP -iTCP:8765 -sTCP:LISTEN`, then stop the other process or use `--port` and the same port in the tunnel and `stt.config.url`. |
| `401` from the bridge | The client token differs from `.stt_bridge_token`: copy it again. |
| Pill shows "Recording failed" | Microphone permission is missing for Hammerspoon, or `rec` is not installed (`brew install sox`). |
| Nothing is pasted / text went to the wrong window | Accessibility permission is missing, or the clipboard changed during transcription (the pill says so). Press Ctrl+F2 and Enter to paste the latest transcript again; every transcript is in `~/.local/share/gemini-stt/history/`. |
| Wrong spellings | Check that the term appears in `--prompt-dump`, run `gemini-stt-vocab add TERM` (or select it and press Option+F2), or enable screen context. |
| Dictation stops by itself | Recording is capped at `stt.config.maxSeconds`; the clip is kept in the history and Shift+F2 re-sends it. |
| Retries for a long time | Set `STT_TOTAL_DEADLINE` (e.g. 45) in the bridge environment. |

## 9. Security model

Nothing in this repository contains a key, host name or user name: every machine-specific value is an option (`--project`, `--remote`, `--port`) or a placeholder. Keep it that way in forks.

- **Secrets stay local and git-ignored**: `.gemini_api_key`, `.stt_bridge_token` (created with mode 600, refused if broader) and `vocab.txt`. The client keeps its copy of the token in `~/.config/gemini-stt/token` (mode 600).
- **No network exposure**: the bridge binds `127.0.0.1` and warns if `--host` is anything else. Remote use goes through an ssh tunnel, so only someone who can already ssh to the host can reach it. Never put it behind a public port or reverse proxy.
- **Every endpoint needs the token** (constant-time compare). The bridge sends no CORS headers, so a web page cannot read its responses, and it cannot add the `Authorization` header without a preflight the bridge does not answer. The `/usage` page also checks `Host` against DNS rebinding and uses an HttpOnly, SameSite=Strict cookie.
- **Untrusted text in the prompt**: screen context, repository files and shell history all go to Gemini. Secret-shaped strings in screen context are redacted, and the text is marked as data only. A prompt injection could at worst change the transcript. The clients paste the text but never press Enter, so read before you send. Keep password managers on `denyApps`, and use `--no-shell-history` if your history may contain secrets.
- **Updates are manual**: nothing auto-pulls this repository. Review `git pull` diffs before you re-run `macos/install.sh`, since the bridge runs with your user's permissions and your API key.
- **Usage log**: metadata only (time, model, tokens, latency, outcome), never audio, text, prompts or keys.

