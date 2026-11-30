# macOS client

A [Hammerspoon](https://www.hammerspoon.org/) module that turns `gemini-stt-bridge` into system-wide dictation on macOS: press F2 (or hold F3), speak, and the transcript is pasted into the focused app. It talks to the bridge's OpenAI-compatible endpoint, so the bridge can run on the same Mac or on another machine reached through an ssh tunnel.

- `gemini_stt.lua`: the client. Records with SoX `rec`, shows a small status pill at the bottom of the screen (level meter while listening, spinner while transcribing, error message with retry/dismiss), and pastes with Cmd+V, restoring the previous clipboard afterwards. Esc cancels. Cues use macOS system sounds (Tink, Pop, Basso) unless you configure your own files.
  - Every recording is kept in `~/.local/share/gemini-stt/history/<timestamp>.wav`, plus a `.txt` transcript on success. The newest `historyKeep` (200) are kept. A failed or no-speech transcription shows a retry button; `stt.retry()` re-sends the last recording and `stt.lastRecording()` returns its path.
  - Uploads are compressed to OGG Vorbis with `sox in.wav -C 0 out.ogg`, about a tenth of the WAV size, which matters on slow tunnels: a 174 s clip took 29 s end to end as WAV and 7 s as OGG. If sox fails, the WAV is sent instead. Set `stt.config.compress = false` to always send WAV.
- `stt_screen_ocr.swift`: optional helper that OCRs the frontmost window with the Vision framework, for screen context in apps without a text API.
- `install.sh`: one-command, idempotent setup of the bridge and/or the client (LaunchAgents, tunnel, token, Hammerspoon config, vocabulary command).
- `launchd/`: LaunchAgent templates for the bridge and for the ssh tunnel, for manual setup.

## Clipboard and past transcripts

Delivery follows the Codex desktop app. When the transcript is ready, the client backs up the clipboard, puts the text on it and presses Cmd+V. If nothing else wrote the clipboard in the meantime, it restores the backup 0.7 s later, so your clipboard is unchanged afterwards. If you copied something after you stopped speaking, it keeps your clipboard and does not paste ("Your clipboard changed"). Without Accessibility permission, the transcript is left on the clipboard for a manual Cmd+V.

So a transcript is never lost when a paste lands in the wrong window:

- **Cmd+F2** (`stt.chooseTranscript()`; Ctrl+F2 is taken by macOS for "Move focus to the menu bar") opens a searchable list of past transcripts, newest first, with time and length. Enter pastes into the app you were in; Cmd+Enter only copies. Enter on the first row re-pastes the latest one.
- `stt.pasteLast()` re-pastes the newest transcript, and `stt.history(n)` returns the newest `n` entries as `{ path, time, text }`.
- From a shell: `ls -t ~/.local/share/gemini-stt/history/*.txt | head`, or `grep -l "some phrase" ~/.local/share/gemini-stt/history/*.txt`.

## Vocabulary

Select a term anywhere and press Option+F2 (`stt.addSelectionToVocab()`) to add it to the bridge's vocabulary file, or run `gemini-stt-vocab add TERM` / `rm TERM` / `list`. With a remote bridge, `install.sh client --remote HOST` makes `~/.local/bin/gemini-stt-vocab` an ssh wrapper, so the same command works from the laptop. Terms apply to the next dictation.

## Screen context

When recording starts, the client captures the text of the frontmost window in parallel and sends it as the bridge's optional `screen_context` field. The bridge redacts and caps it and gives it to Gemini as spelling hints, which helps with names, paths and identifiers that are visible on screen but not in `--repo`, for example in a chat UI or a terminal on another host.

| Frontmost app | Capture | Typical time |
|---|---|---|
| Arc, Google Chrome | visible page text and focused input through AppleScript `execute javascript` | ~0.2 s |
| cmux (terminal app) | `cmux read-screen` (terminal) or `cmux browser eval` (browser surface) | ~0.3 s |
| anything else | window screenshot + Vision OCR via `stt-screen-ocr`, if installed | 1-2 s |
| password managers, System Settings, Keychain, Messages, WeChat | nothing | - |

Capture never delays a normal recording: after you stop, the client waits at most `ctxWaitAfterStop` (0.4 s) for it, then sends without context. Add bundle IDs to `stt.config.denyApps` to exclude more apps, or set `stt.config.screenContext = false` to turn it off. Screen text leaves the Mac (to the bridge, then Gemini), and redaction is pattern-based, so keep sensitive apps on the deny list.

## Setup

**Quick way:** `macos/install.sh bridge --project DIR` on the Mac with the key, then `macos/install.sh client [--remote HOST]` on the Mac you dictate on, then `macos/install.sh check`. See section 0 of [SETUP_FOR_AGENTS.md](../SETUP_FOR_AGENTS.md) for the options and what gets installed. The manual steps below do the same thing by hand.

1. Install the tools and grant permissions:

   ```bash
   brew install --cask hammerspoon
   brew install sox
   ```

   In System Settings > Privacy & Security, allow Hammerspoon under Accessibility (hotkeys and paste) and Microphone. Screen Recording is needed only for the OCR fallback. Chrome additionally needs View > Developer > Allow JavaScript from Apple Events; the first capture from Arc or Chrome asks for Automation access.

2. Run the bridge (see the main README) and copy its token to the Mac, readable only by you:

   ```bash
   mkdir -p ~/.config/gemini-stt
   (umask 077; scp your-remote-host:workspace/stt/.stt_bridge_token ~/.config/gemini-stt/token)
   ```

   If the bridge runs on this Mac, copy the local `.stt_bridge_token` instead.

3. Install the module and bind keys in `~/.hammerspoon/init.lua`:

   ```bash
   cp macos/gemini_stt.lua ~/.hammerspoon/
   ```

   ```lua
   stt = require("gemini_stt")
   stt.bind("f2", "toggle")                                   -- press to start, press again to finish
   stt.bind("f3", "hold")                                     -- hold to talk, release to finish
   hs.hotkey.bind({ "shift" }, "f2", function() stt.retry() end)   -- re-send the last recording
   hs.hotkey.bind({ "alt" }, "f2", function() stt.addSelectionToVocab() end)   -- add the selected term
   hs.hotkey.bind({ "cmd" }, "f2", function() stt.chooseTranscript() end)   -- find a past transcript
   ```

   Reload Hammerspoon. On laptops whose F-keys default to media keys, hold fn or change the keyboard setting. Other options are in `M.config` at the top of the module (bridge URL, token path, sounds, error timeout, pill position, history directory and size, compression).

4. Optional OCR helper:

   ```bash
   mkdir -p ~/.local/bin
   swiftc -O macos/stt_screen_ocr.swift -o ~/.local/bin/stt-screen-ocr
   ```

### Bridge on another machine over ssh

The bridge listens on loopback only. To use it from a laptop, forward the port over ssh instead of binding it to a network interface:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 your-remote-host
```

`launchd/com.example.stt-tunnel.plist` keeps that tunnel up as a LaunchAgent (key-based ssh required), and `launchd/com.example.gemini-stt-bridge.plist` runs the bridge on a macOS host. Replace the placeholders in both. On a Standard-tier key, set `STT_SERVICE_TIER=standard` and a longer `STT_READ_TIMEOUT` in the bridge's environment; `STT_TOTAL_DEADLINE` stops retries after the client has given up.

With the tunnel up, the usage report is also reachable from the laptop at `http://127.0.0.1:8765/usage` (open the link printed by `gemini-stt-usage --url` on the bridge host once).

## Check it

```bash
# bridge reachable through the tunnel (expects 200 and the gemini-stt model)
curl -s -H "Authorization: Bearer $(cat ~/.config/gemini-stt/token)" http://127.0.0.1:8765/v1/models

# full round trip with a spoken test file, including a screen_context hint
say -o /tmp/stt-test.wav --data-format=LEI16@16000 "open the open VLA sim to real config"
curl -s -H "Authorization: Bearer $(cat ~/.config/gemini-stt/token)" \
  -F model=gemini-stt -F file=@/tmp/stt-test.wav \
  -F 'screen_context=configs/openvla_sim2real.yaml' \
  http://127.0.0.1:8765/v1/audio/transcriptions
```

In the Hammerspoon console, `stt._transcribeFile("/tmp/stt-test.wav")` runs the same file through the pill and pastes the result.
