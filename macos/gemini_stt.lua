-- gemini_stt.lua: Hammerspoon client for gemini-stt-bridge (macOS).
--
-- Press a hotkey, speak, release or press again: the audio is recorded with SoX `rec`, posted to the bridge's
-- OpenAI-compatible /v1/audio/transcriptions endpoint and the transcript is pasted into the focused app.
-- While recording, the text visible in the frontmost window is captured in parallel and sent as the optional
-- `screen_context` field, so on-screen names, paths and identifiers are spelled correctly.
--
-- Status is shown as a small pill at the bottom of the screen: a 6-bar level meter while listening, a spinner while transcribing, and a red
-- message with retry/dismiss buttons on errors. Esc cancels while recording or transcribing.
--
-- Usage in ~/.hammerspoon/init.lua (nothing is bound on load):
--   stt = require("gemini_stt")
--   stt.config.url = "http://127.0.0.1:8765/v1/audio/transcriptions"   -- optional, this is the default
--   stt.bind("f2", "toggle")   -- press to start, press again to finish
--   stt.bind("f3", "hold")     -- hold to talk, release to finish (< holdMinSeconds => silent cancel)
--   hs.hotkey.bind({ "shift" }, "f2", function() stt.retry() end)   -- re-send the last recording
--   hs.hotkey.bind({ "alt" }, "f2", function() stt.addSelectionToVocab() end)   -- teach it the selected term
-- Recordings are kept in config.historyDir (with a .txt transcript on success) and uploaded as OGG Vorbis when
-- sox is available.
-- API: M.toggle(), M.start(), M.stop(), M.cancel(), M.retry(), M.lastRecording(), M.bind(), M.unbind([key]),
--      M.config
local M = {}

local HOME = os.getenv("HOME")
local TMP = os.getenv("TMPDIR") or "/tmp/"
local function firstExisting(paths)
  for _, p in ipairs(paths) do if hs.fs.attributes(p) then return p end end
  return paths[1]
end
M.config = {
  rec = firstExisting({ "/opt/homebrew/bin/rec", "/usr/local/bin/rec" }),   -- brew install sox
  sox = firstExisting({ "/opt/homebrew/bin/sox", "/usr/local/bin/sox" }),   -- OGG compression before upload
  compress = true,           -- upload OGG Vorbis (~10x smaller than WAV); falls back to WAV if sox fails
  curl = "/usr/bin/curl",
  url = "http://127.0.0.1:8765/v1/audio/transcriptions",
  tokenFile = HOME .. "/.config/gemini-stt/token",   -- copy of the bridge's .stt_bridge_token (mode 600)
  wav = TMP .. "gemini_stt.wav",
  sampleRate = 16000,
  maxSeconds = 300,
  minSeconds = 0.3,          -- recorded audio shorter than this => "didn't catch that"
  holdMinSeconds = 0.25,     -- "hold" binding released sooner than this => cancel silently
  showTimer = false,         -- true => subtle m:ss right of the bars (pill 96 wide)
  anchor = "bottom",         -- "bottom" or "caret" (near the AX text cursor, falls back to bottom)
  gain = 1.0,                -- multiply mic RMS before the level curve
  errorTimeout = 6,          -- seconds before an error pill hides itself; 0 = keep until dismissed
  sounds = true,
  soundVolume = 1.0,
  soundStart = "Tink",       -- macOS system sound names, or absolute paths to sound files
  soundStop = "Pop",
  soundError = "Basso",
  onText = nil,              -- optional function(text): replaces paste (used for tests)
  -- history: every recording is kept as <ts>.wav (+ <ts>.txt transcript on success), so nothing is lost
  historyDir = HOME .. "/.local/share/gemini-stt/history",
  historyKeep = 200,         -- newest recordings kept; older wav/txt pairs are pruned (0 = keep no history)
  vocabCmd = HOME .. "/.local/bin/gemini-stt-vocab",   -- used by M.addSelectionToVocab() (see macos/install.sh)
  -- screen context: text of the frontmost window, sent as spelling hints (the bridge redacts and caps it)
  screenContext = true,
  denyApps = {},             -- extra bundle IDs never to capture, e.g. { ["com.example.secret"] = true }
  cmux = "/Applications/cmux.app/Contents/Resources/bin/cmux",   -- used only when cmux is frontmost
  osascript = "/usr/bin/osascript",
  ocr = HOME .. "/.local/bin/stt-screen-ocr",   -- build from stt_screen_ocr.swift; needs Screen Recording
  ctxFile = TMP .. "gemini_stt_screen.txt",
  ctxMaxBytes = 24000,       -- client cap (keeps the bottom); bridge caps again after redaction
  ctxWaitAfterStop = 0.4,    -- max extra wait for a slow capture after stop, then send without it
}
local C = M.config

-- -------- state --------
-- idle | listening | transcribing | error.  `live` = mic has delivered audio (rec cold start ~0.3-0.6 s).
local state = "idle"
local live, pendingStop = false, false
local recTask, curlTask, encTask, escKey, ticker, hideTimer
local sessionStart, firstAudioAt, stopAt = nil, nil, nil
local targetApp
local lastWav = nil
local errCanRetry = false

-- -------- sounds --------
local soundCache = {}
local function play(which)
  if not C.sounds then return end
  local name = C[which]; if not name then return end
  local s = soundCache[name]
  if not s then
    s = (name:sub(1, 1) == "/" and hs.sound.getByFile(name)) or hs.sound.getByName(name)
    soundCache[name] = s
  end
  if s then s:stop(); s:volume(C.soundVolume); s:play() end
end

-- -------- history --------
local function mkdirp(path)
  local acc = ""
  for part in path:gmatch("[^/]+") do acc = acc .. "/" .. part; hs.fs.mkdir(acc) end
end
-- Move a finished recording into the history directory and prune old ones; returns the new path (or src).
local function archiveRecording(src)
  if (C.historyKeep or 0) <= 0 then return src end
  mkdirp(C.historyDir)
  local base = C.historyDir .. "/" .. os.date("%Y%m%d-%H%M%S")
  local dst, n = base .. ".wav", 1
  while hs.fs.attributes(dst) do n = n + 1; dst = base .. "-" .. n .. ".wav" end
  if not os.rename(src, dst) then return src end
  local files = {}
  for f in hs.fs.dir(C.historyDir) do if f:match("%.wav$") then files[#files + 1] = f end end
  table.sort(files)
  for i = 1, #files - C.historyKeep do
    os.remove(C.historyDir .. "/" .. files[i])
    os.remove(C.historyDir .. "/" .. files[i]:gsub("%.wav$", ".txt"))
  end
  return dst
end
local function saveTranscript(wavPath, text)
  if not wavPath:find(C.historyDir, 1, true) then return end
  local f = io.open((wavPath:gsub("%.wav$", ".txt")), "w")
  if f then f:write(text, "\n"); f:close() end
end

-- -------- level meter --------
local WEIGHTS = { 0.55, 0.8, 1, 0.95, 0.75, 0.5 }
local meter = { bars = {}, inputLevel = 0, inputTime = -math.huge, elapsed = 0, levels = {} }
local function meterReset()
  meter.inputLevel, meter.inputTime, meter.elapsed = 0, -math.huge, 0
  for i = 1, #WEIGHTS do meter.bars[i] = 0; meter.levels[i] = 0 end
end
local function levelCurve(rms)   -- perceptual curve: small noise floor, then a gentle power law
  return math.min(1, math.max(0, rms - 0.004) / 0.18) ^ 0.55
end
local function meterReceive(level, t) meter.inputLevel = math.min(1, math.max(0, level)); meter.inputTime = t end
local function meterAdvance(dt, now)
  dt = math.min(math.max(dt, 0), 1 / 15)
  meter.elapsed = meter.elapsed + dt
  local input = (now - meter.inputTime <= 0.3) and meter.inputLevel or 0
  for i, w in ipairs(WEIGHTS) do
    local t = i - 1
    local wiggle = 0.75 + 0.25 * math.sin(meter.elapsed * (4.0 + 0.6 * t) + 1.3 * t)
    local target = math.min(math.max(input * w * wiggle, 0), 1)
    local tau = target > meter.bars[i] and 0.05 or 0.2
    meter.bars[i] = meter.bars[i] + (target - meter.bars[i]) * (1 - math.exp(-dt / tau))
    local a = 2 * meter.elapsed - 0.06 * t           -- intro ripple
    local u = 0
    if a >= 0 then
      if a < 0.18 then u = 0.5 - 0.5 * math.cos(math.pi * a / 0.18)
      elseif a < 0.23 then u = 1
      elseif a < 0.53 then u = 0.5 + 0.5 * math.cos(math.pi * (a - 0.23) / 0.3) end
    end
    meter.levels[i] = math.max(meter.bars[i], u)
  end
end
meterReset()

-- -------- overlay (hs.canvas) --------
local CW, CH = 340, 64              -- canvas window; pill is drawn bottom-centred inside it
local MARGIN_BOTTOM = 12            -- room for the shadow below the pill
local GAP_BOTTOM = 16               -- pill bottom sits 16 px above the work area bottom
local TRANS = 0.15                  -- shape transition, seconds
local FONT = ".AppleSystemUIFont"
local MINI = { bg = { 0, 0, 0, 0.70 }, border = { 1, 1, 1, 0.65 * 0.70 } }    -- initial small bar
local FULL = { bg = { 0, 0, 0, 1.00 }, border = { 1, 1, 1, 0.078 * 0.80 } }   -- expanded pill
local TEXT2 = { white = 1, alpha = 0.65 }                                     -- secondary text / spinner
local DANGER = { red = 1, green = 0.45, blue = 0.42, alpha = 1 }  -- error text
local canvas
local E = { bg = 1, bar1 = 2, track = 8, spin = 9, timer = 10, msg = 11, retry = 12, close = 13 }
local shape = { w = 36, h = 8, r = 4, k = 0 }      -- k: 0 = mini surface colours, 1 = expanded
local from, to, t0 = { w = 36, h = 8, r = 4, k = 0, lift = 0 }, { w = 36, h = 8, r = 4, k = 0, lift = 0 }, 0
shape.lift = 0                                      -- error pill sits 4 px higher
local msgText, msgW = "", 0

local function now() return hs.timer.secondsSinceEpoch() end
-- one-shot timer that stays referenced until it fires (unreferenced hs.timer objects can be GC'd)
local pending = {}
local function after(sec, fn)
  local t
  t = hs.timer.doAfter(sec, function() pending[t] = nil; fn() end)
  pending[t] = true
  return t
end

-- ease-in-out cubic bezier for the shape transitions
local function bezier(x1, y1, x2, y2)
  local function cx(t) return 3 * x1 * t * (1 - t) ^ 2 + 3 * x2 * t ^ 2 * (1 - t) + t ^ 3 end
  local function cy(t) return 3 * y1 * t * (1 - t) ^ 2 + 3 * y2 * t ^ 2 * (1 - t) + t ^ 3 end
  return function(x)
    if x <= 0 then return 0 elseif x >= 1 then return 1 end
    local lo, hi = 0, 1
    for _ = 1, 24 do local m = (lo + hi) / 2; if cx(m) < x then lo = m else hi = m end end
    return cy((lo + hi) / 2)
  end
end
local ease = bezier(0.65, 0, 0.35, 1)

local function setShape(w, h, r, k, lift)
  for _, f in ipairs({ "w", "h", "r", "k", "lift" }) do from[f] = shape[f] end
  to.w, to.h, to.r, to.k, to.lift, t0 = w, h, r, k, lift or 0, now()
end
local function snapShape(w, h, r, k)
  for _, f in ipairs({ "w", "h", "r", "k", "lift" }) do shape[f] = 0 end
  shape.w, shape.h, shape.r, shape.k = w, h, r, k
  from.w, from.h, from.r, from.k, from.lift = w, h, r, k, 0
  to.w, to.h, to.r, to.k, to.lift = w, h, r, k, 0
end
local function mix(a, b, k) return { red = a[1] + (b[1] - a[1]) * k, green = a[2] + (b[2] - a[2]) * k,
                                     blue = a[3] + (b[3] - a[3]) * k, alpha = a[4] + (b[4] - a[4]) * k } end

local function caretRect()
  local ok, rect = pcall(function()
    local sys = hs.axuielement.systemWideElement()
    local el = sys:attributeValue("AXFocusedUIElement")
    if not el then return nil end
    local range = el:attributeValue("AXSelectedTextRange")
    if not range then return nil end
    local b = el:parameterizedAttributeValue("AXBoundsForRange", range)
    if b and b.w ~= nil and (b.x ~= 0 or b.y ~= 0) then return b end
  end)
  return ok and rect or nil
end

local function placeCanvas()
  local screen = hs.mouse.getCurrentScreen() or hs.screen.mainScreen()
  local wf = screen:frame()   -- work area (excludes menu bar / Dock)
  local pillBottom = CH - MARGIN_BOTTOM
  local x, y = wf.x + (wf.w - CW) / 2, math.max(wf.y, wf.y + wf.h - GAP_BOTTOM - pillBottom)
  if C.anchor == "caret" then
    local r = caretRect()
    if r then
      x = math.max(wf.x, math.min(r.x + r.w / 2 - CW / 2, wf.x + wf.w - CW))
      y = r.y + r.h + 6 + 30 - pillBottom
      if y + CH > wf.y + wf.h then y = r.y - 6 - pillBottom end
    end
  end
  canvas:topLeft({ x = math.floor(x), y = math.floor(y) })
end

local onMouse   -- forward decl (error-pill buttons)

local function ensureCanvas()
  if canvas then return end
  canvas = hs.canvas.new({ x = 0, y = 0, w = CW, h = CH })
  canvas:level(hs.canvas.windowLevels.overlay)
  canvas:behavior({ "canJoinAllSpaces", "stationary", "ignoresCycle" })
  canvas:clickActivating(false)
  canvas[E.bg] = { type = "rectangle", action = "strokeAndFill", fillColor = mix(MINI.bg, MINI.bg, 0),
                   strokeColor = mix(MINI.border, MINI.border, 0), strokeWidth = 1,
                   roundedRectRadii = { xRadius = 4, yRadius = 4 },
                   -- soft drop shadow
                   withShadow = true, shadow = { blurRadius = 10, color = { white = 0, alpha = 0.25 }, offset = { h = -4, w = 0 } },
                   frame = { x = 0, y = 0, w = 36, h = 8 } }
  for i = 1, 6 do
    canvas[E.bar1 + i - 1] = { type = "rectangle", action = "skip", fillColor = { white = 1, alpha = 1 },
                               roundedRectRadii = { xRadius = 1, yRadius = 1 }, frame = { x = 0, y = 0, w = 2, h = 3 } }
  end
  -- 14 px ring spinner: faint full track plus a 3/4 arc
  local S = 14 / 24
  canvas[E.track] = { type = "circle", action = "skip", strokeColor = { white = 1, alpha = 0.65 * 0.3 },
                      strokeWidth = 2 * S, radius = 7 * S, center = { x = 0, y = 0 } }
  canvas[E.spin] = { type = "arc", action = "skip", strokeColor = TEXT2, strokeWidth = 2 * S, arcRadii = false,
                     radius = 7 * S, center = { x = 0, y = 0 }, startAngle = 0, endAngle = 270 }
  canvas[E.timer] = { type = "text", action = "skip", text = "", textFont = "Menlo", textSize = 10,
                      textColor = { white = 1, alpha = 0.4 }, textAlignment = "left", frame = { x = 0, y = 0, w = 30, h = 13 } }
  canvas[E.msg] = { type = "text", action = "skip", text = "", textFont = FONT, textSize = 11, textColor = DANGER,
                    textAlignment = "left", textLineBreak = "truncateTail", frame = { x = 0, y = 0, w = 10, h = 15 } }
  canvas[E.retry] = { type = "text", action = "skip", id = "retry", text = "↻", textFont = FONT, textSize = 13,
                      textColor = TEXT2, textAlignment = "center", trackMouseUp = true, frame = { x = 0, y = 0, w = 20, h = 20 } }
  canvas[E.close] = { type = "text", action = "skip", id = "close", text = "✕", textFont = FONT, textSize = 10,
                      textColor = TEXT2, textAlignment = "center", trackMouseUp = true, frame = { x = 0, y = 0, w = 20, h = 20 } }
end

local function fmtTime(s) s = math.floor(s); return string.format("%d:%02d", s // 60, s % 60) end

local function errorLayout()
  -- 8 px padding and gaps; message truncated at 260 px; 20 px buttons
  local tw = math.min(260, math.ceil(canvas:minimumTextSize(E.msg, msgText).w))
  local w = 8 + tw + 8 + (errCanRetry and 28 or 0) + 20 + 8
  return math.min(320, w), tw
end

local function pillTargetFor(st)
  if st == "listening" or st == "transcribing" then
    return C.showTimer and 100 or 76, 28, 14, 1, 0         -- 76x28 capsule
  end
  if st == "error" then
    local w, tw = errorLayout(); msgW = tw
    return w, 32, 16, 1, 4                                -- fits the message, at most 320 wide
  end
  return 36, 8, 4, 0, 0                                   -- initial 36x8 bar
end

local lastTick
local function render()
  local t = now()
  local dt = lastTick and (t - lastTick) or 0
  lastTick = t
  local e = ease(math.min(1, (t - t0) / TRANS))
  for _, f in ipairs({ "w", "h", "r", "k", "lift" }) do shape[f] = from[f] + (to[f] - from[f]) * e end

  local px = (CW - shape.w) / 2
  local py = CH - MARGIN_BOTTOM - shape.lift - shape.h
  local bg = canvas[E.bg]
  bg.frame = { x = px, y = py, w = shape.w, h = shape.h }
  bg.roundedRectRadii = { xRadius = shape.r, yRadius = shape.r }
  bg.fillColor = mix(MINI.bg, FULL.bg, shape.k)
  bg.strokeColor = mix(MINI.border, FULL.border, shape.k)

  local cy = py + shape.h / 2
  local settled = e >= 1
  local zoneW = (C.showTimer and (state == "listening" or state == "transcribing")) and 76 or shape.w
  local cx = px + zoneW / 2 + ((C.showTimer and zoneW == 76) and 4 or 0)
  -- bars: 2 px wide, 5 px pitch, 3..16 px tall
  if state == "listening" then
    if live then meterAdvance(dt, t) end
    local show = shape.h >= 20
    for i = 1, 6 do
      local el = canvas[E.bar1 + i - 1]
      if show then
        local h = 3 + meter.levels[i] * (16 - 3)
        el.action = "fill"
        el.frame = { x = cx - 13.5 + 5 * (i - 1), y = cy - h / 2, w = 2, h = h }
      else el.action = "skip" end
    end
  else
    for i = 1, 6 do canvas[E.bar1 + i - 1].action = "skip" end
  end
  -- spinner while transcribing: one turn per 2 s in 6 degree steps
  if state == "transcribing" then
    local ang = (math.floor((t % 2) * 30) * 6) % 360
    canvas[E.track].action = "stroke"; canvas[E.track].center = { x = cx, y = cy }
    canvas[E.spin].action = "stroke"; canvas[E.spin].center = { x = cx, y = cy }
    canvas[E.spin].startAngle = ang; canvas[E.spin].endAngle = ang + 270
  else
    canvas[E.track].action = "skip"; canvas[E.spin].action = "skip"
  end
  -- optional timer (off by default)
  if C.showTimer and settled and (state == "listening" or state == "transcribing") and firstAudioAt then
    local el = canvas[E.timer]
    el.action = "fill"
    el.text = fmtTime(math.max(0, (stopAt or t) - firstAudioAt))
    el.frame = { x = px + 70, y = cy - 6.5, w = 30, h = 13 }
  else
    canvas[E.timer].action = "skip"
  end
  -- error pill: message + [retry] + dismiss
  if state == "error" and settled then
    canvas[E.msg].action = "fill"; canvas[E.msg].text = msgText
    canvas[E.msg].frame = { x = px + 8, y = cy - 7.5, w = msgW + 2, h = 15 }
    local bx = px + 8 + msgW + 8
    if errCanRetry then
      canvas[E.retry].action = "fill"; canvas[E.retry].frame = { x = bx, y = cy - 10, w = 20, h = 20 }
      bx = bx + 28
    else canvas[E.retry].action = "skip" end
    canvas[E.close].action = "fill"; canvas[E.close].frame = { x = bx, y = cy - 8, w = 20, h = 20 }
  else
    canvas[E.msg].action = "skip"; canvas[E.retry].action = "skip"; canvas[E.close].action = "skip"
  end

  -- auto-stop at max length
  if state == "listening" and firstAudioAt and t - firstAudioAt >= C.maxSeconds then M.stop() end
end

local function stopTicker() if ticker then ticker:stop() end; ticker = nil; lastTick = nil end

local function showOverlay()
  ensureCanvas()
  if not canvas:isShowing() then
    snapShape(36, 8, 4, 0)            -- appear as the small bar, then grow into the pill
    placeCanvas(); canvas:show()
  end
  if not ticker then lastTick = nil; ticker = hs.timer.doEvery(1 / 30, function()
    local ok, err = pcall(render); if not ok then print("gemini_stt render: " .. tostring(err)) end
  end) end
end

local function hideOverlay()          -- hide immediately, no fade
  stopTicker()
  if canvas then canvas:mouseCallback(nil); canvas:hide() end
end

local function setState(st)
  state = st
  if hideTimer then hideTimer:stop(); hideTimer = nil end
  if st == "idle" then
    if escKey then escKey:disable() end
    return hideOverlay()
  end
  showOverlay()
  setShape(pillTargetFor(st))
  if st == "error" then
    if escKey then escKey:disable() end
    canvas:mouseCallback(onMouse)    -- only the error pill takes clicks
    if (C.errorTimeout or 0) > 0 then
      hideTimer = hs.timer.doAfter(C.errorTimeout, function() if state == "error" then setState("idle") end end)
    end
  else
    canvas:mouseCallback(nil)
    if not escKey then escKey = hs.hotkey.new({}, "escape", function() M.cancel() end) end
    escKey:enable()
  end
  pcall(render)
end

local function showError(text, canRetry)
  msgText, errCanRetry = text, canRetry and true or false
  play("soundError")
  setState("error")
end

onMouse = function(_, msg, id)
  if msg ~= "mouseUp" then return end
  if id == "retry" then M.retry() elseif id == "close" then M.cancel() end
end

-- -------- recording --------
-- hs.task delivers stdout as UTF-8 text, so raw PCM cannot be streamed into Lua. Instead a tiny perl
-- wrapper runs `rec` (raw 16-bit PCM on a pipe, --buffer 1344 => one chunk per ~42 ms at 16 kHz), writes the WAV
-- itself, and prints one RMS line per chunk ("L 0.01234") for the meter. SIGINT/SIGTERM => it stops rec,
-- drains the pipe, patches the WAV header and prints "END <bytes>".
local PERL = "/usr/bin/perl"
local PERL_REC = [==[
use strict; my ($out, $sr, @rec) = @ARGV;
open(my $F, ">", $out) or die "open $out: $!"; binmode $F; print $F "\0" x 44;
my $pid = open(my $R, "-|", @rec) or die "rec: $!"; binmode $R;
$SIG{INT} = $SIG{TERM} = sub { kill 'INT', $pid };
$| = 1; my ($n, $buf) = (0, "");
while (1) {
  my $r = sysread($R, $buf, 1344);
  if (!defined $r) { next if $!{EINTR}; last }
  last if $r == 0;
  print $F $buf; $n += $r;
  my @s = unpack("s<*", $buf); next unless @s;
  my $q = 0; $q += $_ * $_ for @s;
  printf "L %.5f\n", sqrt($q / @s) / 32768;
}
close $R;
seek $F, 0, 0;
print $F pack("A4VA4A4VvvVVvvA4V", "RIFF", 36 + $n, "WAVE", "fmt ", 16, 1, 1, $sr, $sr * 2, 2, 16, "data", $n);
close $F; print "END $n\n";
]==]

local lineBuf = ""
local function onLevelLine(line)
  local v = line:match("^L ([%d%.]+)")
  if not v then return end
  local t = now()
  meterReceive(levelCurve(tonumber(v) * C.gain), t)
  if state == "listening" and not live then
    live, firstAudioAt = true, t
    meter.elapsed = 0                       -- intro ripple + start cue once the mic is live
    play("soundStart")
    if pendingStop then pendingStop = false; M.stop() end
  end
end
local function onRecOutput(out)
  if not out or out == "" then return end
  lineBuf = lineBuf .. out
  for line in lineBuf:gmatch("([^\n]*)\n") do onLevelLine(line) end
  lineBuf = lineBuf:match("([^\n]*)$") or ""
end

-- -------- screen context --------
-- Never capture these apps (password managers, system settings, messaging); extend with config.denyApps.
local DENY = {
  ["com.1password.1password"] = true, ["com.agilebits.onepassword7"] = true,
  ["com.apple.keychainaccess"] = true, ["com.apple.systempreferences"] = true,
  ["com.apple.Passwords"] = true, ["com.bitwarden.desktop"] = true,
  ["com.apple.MobileSMS"] = true, ["com.tencent.xinWeChat"] = true,
}
local BROWSER_JS_APPS = {   -- AppleScript "execute javascript" (Chrome needs View>Developer>Allow JavaScript from Apple Events)
  ["company.thebrowser.Browser"] = "Arc",
  ["com.google.Chrome"] = "Google Chrome",
}

-- Text visible in the viewport plus the focused input of a web page (never a password field), ~12 KB max.
local VISIBLE_JS = [[(() => {
  const H = innerHeight, W = innerWidth, out = [], seen = new Set();
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let node, len = 0;
  while ((node = walker.nextNode()) && len < 12000) {
    const t = node.nodeValue.replace(/\s+/g, ' ').trim();
    if (t.length < 2 || seen.has(t)) continue;
    const el = node.parentElement;
    if (!el) continue;
    const r = el.getBoundingClientRect();
    if (r.bottom < 0 || r.top > H || r.right < 0 || r.left > W || r.width == 0) continue;
    const s = getComputedStyle(el);
    if (s.visibility == 'hidden' || s.display == 'none') continue;
    seen.add(t); out.push(t); len += t.length + 1;
  }
  const a = document.activeElement;
  let focused = '';
  if (a && (a.isContentEditable || /INPUT|TEXTAREA/.test(a.tagName)) && a.type != 'password')
    focused = (a.value || a.innerText || '').slice(-2000);
  return 'Page: ' + document.title + '\n' + focused + '\n' + out.join('\n');
})()]]

local ctx = { gen = 0, text = nil, done = true, tasks = {}, waiter = nil }
M.ctx = ctx

local function ctxFinish(gen, text, how)
  if gen ~= ctx.gen or ctx.done then return end
  ctx.done = true
  if text and #text > 0 then
    if #text > C.ctxMaxBytes then text = text:sub(-C.ctxMaxBytes) end   -- keep the bottom (latest chat/terminal lines)
    ctx.text = (how and ("[" .. how .. "]\n") or "") .. text
  end
  if ctx.waiter then local w = ctx.waiter; ctx.waiter = nil; w() end
end

local function ctxTask(gen, cmd, args, onOut)
  local t = hs.task.new(cmd, function(code, out, _)
    if code == 0 then onOut(out or "") else ctxFinish(gen, nil) end
  end, args)
  table.insert(ctx.tasks, t)
  if not t:start() then ctxFinish(gen, nil) end
end

local function startContextCapture()
  ctx.gen = ctx.gen + 1
  local gen = ctx.gen
  ctx.text, ctx.done, ctx.tasks, ctx.waiter = nil, false, {}, nil
  if not C.screenContext then return ctxFinish(gen, nil) end
  local app = hs.application.frontmostApplication()
  local bid = app and app:bundleID() or ""
  if DENY[bid] or (C.denyApps or {})[bid] then return ctxFinish(gen, nil) end

  if bid == "com.cmuxterm.app" and hs.fs.attributes(C.cmux) then
    -- cmux: ask which surface has focus, then read its terminal grid or its browser viewport (~0.15 s each).
    ctxTask(gen, C.cmux, { "identify", "--no-caller" }, function(out)
      local ok, info = pcall(hs.json.decode, out)
      local f = ok and type(info) == "table" and info.focused or nil
      if not f or not f.surface_ref then return ctxFinish(gen, nil) end
      if f.is_browser_surface then
        ctxTask(gen, C.cmux, { "browser", "--surface", f.surface_ref, "eval", VISIBLE_JS },
          function(o) ctxFinish(gen, o, "cmux browser") end)
      else
        ctxTask(gen, C.cmux, { "read-screen", "--surface", f.surface_ref, "--lines", "80" },
          function(o) ctxFinish(gen, o, "cmux terminal") end)
      end
    end)
  elseif BROWSER_JS_APPS[bid] then
    local script = 'on run argv\ntell application "' .. BROWSER_JS_APPS[bid] ..
      '" to tell front window to tell active tab to execute javascript (item 1 of argv)\nend run'
    ctxTask(gen, C.osascript, { "-e", script, VISIBLE_JS }, function(o) ctxFinish(gen, o, app:name()) end)
  elseif hs.fs.attributes(C.ocr) then
    -- Everything else (Electron and native apps, other terminals): front-window screenshot + Vision OCR (~1-2 s).
    ctxTask(gen, C.ocr, { "--front" }, function(o) ctxFinish(gen, o, app:name() .. " OCR") end)
  else
    ctxFinish(gen, nil)
  end
end

local function cancelContextCapture()
  ctx.gen = ctx.gen + 1
  for _, t in ipairs(ctx.tasks) do if t:isRunning() then t:terminate() end end
  ctx.tasks, ctx.done, ctx.waiter = {}, true, nil
end

-- Call `fn` once context is ready, or after C.ctxWaitAfterStop seconds, whichever is first.
local function whenContextReady(fn)
  if ctx.done then return fn() end
  local fired = false
  local function go() if not fired then fired = true; fn() end end
  ctx.waiter = go
  after(C.ctxWaitAfterStop, function()
    if not fired then cancelContextCapture(); go() end
  end)
end

local function readToken()
  local f = io.open(C.tokenFile, "r"); if not f then return nil end
  local t = f:read("*l"); f:close()
  return t and t:gsub("%s+", "")
end


-- Text delivery, as in the Codex desktop app: if the clipboard changed after you stopped, keep it and don't paste;
-- otherwise back it up, put the transcript on it, Cmd+V, and restore the backup 0.7 s later if nothing else wrote
-- the clipboard meanwhile. Without Accessibility the transcript is left on the clipboard for a manual Cmd+V.
-- Every transcript is also in the history (Ctrl+F2 = M.chooseTranscript()).
local stopClip = nil   -- pasteboard changeCount when the recording stopped; nil = don't check
local function paste(text)
  if C.onText then return C.onText(text) end
  local clipAtStop = stopClip; stopClip = nil
  if clipAtStop and hs.pasteboard.changeCount() ~= clipAtStop then return showError("Your clipboard changed; Ctrl+F2 to paste the transcript") end
  if not hs.accessibilityState() then
    hs.pasteboard.setContents(text)
    return showError("Text copied, Cmd+V to paste (enable Accessibility to paste automatically)")
  end
  local delay = 0.15
  if targetApp and hs.application.frontmostApplication() ~= targetApp then targetApp:activate(); delay = 0.5 end
  local saved = hs.pasteboard.readAllData()
  hs.pasteboard.setContents(text)
  local cc = hs.pasteboard.changeCount()
  after(delay, function()
    if hs.pasteboard.changeCount() ~= cc then return showError("Your clipboard changed; Ctrl+F2 to paste the transcript") end
    hs.eventtap.keyStroke({ "cmd" }, "v", 0)
    after(0.7, function()
      if saved and hs.pasteboard.changeCount() == cc then hs.pasteboard.writeAllData(saved) end
    end)
  end)
end

local upload
-- Compress before upload: 16 kHz mono WAV is ~32 KB per second of audio, OGG Vorbis at quality 0 is about a
-- tenth of that, which matters on slow links (a 174 s clip over an ~230 KB/s tunnel: 29 s -> 7 s end to end).
-- The WAV stays in the history; if sox is missing or fails, the WAV is uploaded instead.
local function transcribe(path)
  local token = readToken()
  if not token then return showError("Missing token file: " .. C.tokenFile) end
  setState("transcribing")
  local ogg = TMP .. "gemini_stt_upload.ogg"
  os.remove(ogg)
  if not (C.compress and C.sox and hs.fs.attributes(C.sox)) then return upload(path, path, token) end
  encTask = hs.task.new(C.sox, function(code)
    encTask = nil
    if state ~= "transcribing" then return end
    upload(path, (code == 0 and hs.fs.attributes(ogg)) and ogg or path, token)
  end, { path, "-C", "0", ogg })
  if not encTask:start() then encTask = nil; upload(path, path, token) end
end

upload = function(path, file, token)
  whenContextReady(function()
  if state ~= "transcribing" then return end
  local mime = file:match("%.ogg$") and "audio/ogg" or "audio/wav"
  local args = { "-sS", "--max-time", "180", "-H", "Authorization: Bearer " .. token,
                 "-F", "model=gemini-stt", "-F", "file=@" .. file .. ";type=" .. mime }
  os.remove(C.ctxFile)
  if ctx.text then
    local f = io.open(C.ctxFile, "w")
    if f then
      f:write(ctx.text); f:close()
      args[#args + 1] = "-F"; args[#args + 1] = "screen_context=<" .. C.ctxFile .. ";type=text/plain;charset=utf-8"
    end
  end
  args[#args + 1] = C.url
  curlTask = hs.task.new(C.curl, function(code, out, err)
    curlTask = nil
    os.remove(C.ctxFile)
    if state ~= "transcribing" then return end
    local ok, data = pcall(hs.json.decode, out or "")
    if code ~= 0 or not ok or type(data) ~= "table" then
      return showError("Transcription failed (curl " .. tostring(code) .. ") " .. (err or ""):gsub("%s+$", ""):sub(1, 60), true)
    end
    if data.error then return showError("Transcription failed: " .. tostring(data.error.message):sub(1, 70), true) end
    local text = data.text or ""
    if text == "" or text:find("%[NO_SPEECH%]") then return showError("Didn't catch that; recording kept, retry?", true) end
    saveTranscript(path, text)
    setState("idle")
    paste(text)
  end, args)
  if not curlTask:start() then curlTask = nil; showError("Could not start curl", true) end
  end)
end

function M.start()
  if state == "listening" or state == "transcribing" then return end
  os.remove(C.wav)
  stopAt, firstAudioAt, lineBuf = nil, nil, ""
  live, pendingStop = false, false
  sessionStart = now()
  meterReset()
  recTask = hs.task.new(PERL, function(code, out, err)
    recTask = nil
    onRecOutput(out)
    if state == "listening" and not live then     -- rec died before producing audio
      cancelContextCapture()
      return showError("Recording failed (rec " .. tostring(code) .. "); check microphone access")
    end
    if state ~= "listening" or not stopAt then return end   -- cancelled
    local attr = hs.fs.attributes(C.wav)
    local secs = attr and (attr.size - 44) / (2 * C.sampleRate) or 0
    if secs < C.minSeconds then cancelContextCapture(); return showError("Didn't catch that, try again") end
    lastWav = archiveRecording(C.wav)
    transcribe(lastWav)
  end, function(_, out, _) onRecOutput(out); return true end,
  { "-e", PERL_REC, C.wav, tostring(C.sampleRate), C.rec, "--buffer", "1344", "-q",
    "-r", tostring(C.sampleRate), "-c", "1", "-b", "16", "-e", "signed-integer", "-t", "raw", "-" })
  if not recTask:start() then recTask = nil; return showError("Could not start rec (brew install sox)") end
  startContextCapture()   -- parallel with recording; never blocks more than ctxWaitAfterStop after stop
  setState("listening")   -- show the pill at once; cue + ripple follow when the mic is live
end

function M.stop()
  if state ~= "listening" or stopAt then return end
  if not live then pendingStop = true; return end   -- finish as soon as the mic delivers its first chunk
  targetApp = hs.application.frontmostApplication()
  stopClip = hs.pasteboard.changeCount()
  stopAt = now()
  play("soundStop")                                 -- cue as soon as recording stops
  if recTask then recTask:interrupt() end           -- perl stops rec, patches the WAV; exit callback transcribes
end

-- opts.silent: no cue (used for too-short holds)
function M.cancel(opts)
  local silent = type(opts) == "table" and opts.silent
  if state == "listening" then
    local wasLive = live
    stopAt = nil
    local t = recTask; recTask = nil
    state = "idle"
    if t then t:terminate() end
    cancelContextCapture()
    if wasLive and not silent then play("soundStop") end
    setState("idle")
  elseif state == "transcribing" then
    state = "idle"
    cancelContextCapture()
    if encTask then encTask:terminate(); encTask = nil end
    if curlTask then curlTask:terminate(); curlTask = nil end
    setState("idle")
  elseif state == "error" then
    setState("idle")
  end
end

function M.toggle()
  if state == "idle" or state == "error" then M.start()
  elseif state == "listening" then M.stop()
  elseif state == "transcribing" then M.cancel() end
end

function M.retry()
  stopClip = hs.pasteboard.changeCount()   -- clipboard baseline for this delivery
  if lastWav and hs.fs.attributes(lastWav) and (state == "idle" or state == "error") then
    stopAt = stopAt or now(); transcribe(lastWav)
  end
end

-- transcribe an existing 16 kHz mono WAV through the same UI (testing helper)
function M._transcribeFile(path)
  stopClip = hs.pasteboard.changeCount()   -- clipboard baseline for this delivery
  sessionStart = now(); firstAudioAt = sessionStart; stopAt = sessionStart
  transcribe(path)
end

function M.state() return state end

-- -------- transcript history --------
-- M.history(n): newest-first list of { path, time, text } from config.historyDir (<YYYYmmdd-HHMMSS>.txt).
function M.history(n)
  local names = {}
  if hs.fs.attributes(C.historyDir) then
    for f in hs.fs.dir(C.historyDir) do if f:match("^%d+%-%d+%.txt$") then names[#names + 1] = f end end
  end
  table.sort(names, function(a, b) return a > b end)
  local out = {}
  for i = 1, math.min(#names, n or 200) do
    local p = C.historyDir .. "/" .. names[i]
    local fh = io.open(p, "r"); local text = fh and fh:read("*a") or ""; if fh then fh:close() end
    local y, mo, d, h, mi = names[i]:match("^(%d%d%d%d)(%d%d)(%d%d)%-(%d%d)(%d%d)")
    out[#out + 1] = { path = p, time = string.format("%s-%s-%s %s:%s", y, mo, d, h, mi), text = text }
  end
  return out
end

-- Re-paste the newest transcript at the cursor (no new transcription, no cost).
function M.pasteLast()
  local last = M.history(1)[1]
  if not last or last.text == "" then return hs.alert.show("No saved transcripts yet", 1.5) end
  targetApp = hs.application.frontmostApplication(); stopClip = nil
  paste(last.text)
end

-- Searchable picker over past transcripts: Enter pastes into the app you were in, Cmd+Enter only copies.
function M.chooseTranscript()
  local items = {}
  for _, h in ipairs(M.history(C.historyKeep > 0 and C.historyKeep or 200)) do
    if h.text ~= "" then
      local wav = h.path:gsub("%.txt$", ".wav")
      local attr = hs.fs.attributes(wav)
      local secs = attr and math.floor((attr.size - 44) / 32000) or nil
      items[#items + 1] = { text = h.text:gsub("%s+", " "):sub(1, 160), subText = h.time ..
        (secs and string.format("  ·  %d:%02d", secs // 60, secs % 60) or ""), full = h.text }
    end
  end
  if #items == 0 then return hs.alert.show("No saved transcripts yet", 1.5) end
  local prev = hs.application.frontmostApplication()
  M._chooser = M._chooser or hs.chooser.new(function() end)
  M._chooser:completionCallback(function(choice)
    if not choice then return end
    if hs.eventtap.checkKeyboardModifiers().cmd then
      hs.pasteboard.setContents(choice.full); return hs.alert.show("Copied", 1)
    end
    targetApp = prev; stopClip = nil
    after(0.1, function() paste(choice.full) end)
  end)
  M._chooser:placeholderText("Search past dictations (Enter pastes, Cmd+Enter copies)"):searchSubText(true):choices(items):show()
end

function M.lastRecording() return lastWav end   -- path of the last recording (in the history directory)
function M._archive(path) return archiveRecording(path) end   -- test hook
function M.captureNow() startContextCapture() end   -- debug: then inspect M.ctx
function M._meterLevels() return meter.levels end
function M._feed(rms) onLevelLine(string.format("L %.5f", rms)) end   -- test: inject one level chunk
function M._showError(text, canRetry) showError(text, canRetry) end
function M._snapshot(path)   -- render the overlay canvas to a PNG (no Screen Recording permission needed)
  if canvas then pcall(render); return canvas:imageFromCanvas():saveToFile(path) end
end

-- -------- vocabulary --------
-- Adds the selected text (copied with Cmd+C, clipboard restored) to the bridge's vocabulary via config.vocabCmd,
-- which is `gemini-stt-vocab` locally or an ssh wrapper around it (macos/install.sh creates either).
function M.addSelectionToVocab()
  local before, saved = hs.pasteboard.changeCount(), hs.pasteboard.readAllData()
  hs.eventtap.keyStroke({ "cmd" }, "c", 0)
  after(0.2, function()
    local term = hs.pasteboard.changeCount() ~= before and hs.pasteboard.getContents() or nil
    if saved then hs.pasteboard.writeAllData(saved) end
    term = term and term:gsub("^%s+", ""):gsub("%s+$", "")
    if not term or term == "" or #term > 80 or term:find("\n") then
      return hs.alert.show("Vocabulary: select one term first (single line, at most 80 characters)", 2)
    end
    if not hs.fs.attributes(C.vocabCmd) then return hs.alert.show("Vocabulary: missing " .. C.vocabCmd, 3) end
    M._vocabTask = hs.task.new(C.vocabCmd, function(code, out, err)
      M._vocabTask = nil
      hs.alert.show(code == 0 and ("Vocabulary: " .. (out or ""):gsub("%s+$", ""))
        or ("Vocabulary failed: " .. (err or ""):sub(1, 120)), 2)
    end, { "add", term })
    M._vocabTask:start()
  end)
end

-- -------- hotkey bindings --------
-- mode "toggle": press to start, press again to finish (press while transcribing = cancel).
-- mode "hold":   record while held, release to finish; released within holdMinSeconds => silent cancel.
--                Pressing it while a toggle session is recording finishes that session.
M.hotkeys, M._handlers = {}, {}
function M.bind(mods, key, mode)
  if type(mods) == "string" then mods, key, mode = {}, mods, key end   -- M.bind("f2"[, mode])
  mode = mode or "toggle"
  M.unbind(key)
  local pressedAt, owns
  local function pressed()
    if mode == "toggle" then return M.toggle() end
    pressedAt, owns = now(), false
    if state == "idle" or state == "error" then M.start(); owns = (state == "listening")
    elseif state == "listening" then M.stop()
    elseif state == "transcribing" then M.cancel() end
  end
  local function released()
    if mode ~= "hold" or not owns then return end
    owns = false
    if state ~= "listening" then return end          -- already cancelled (Esc) / errored
    if now() - pressedAt < C.holdMinSeconds then M.cancel({ silent = true }) else M.stop() end
  end
  local hk = hs.hotkey.bind(mods, key, pressed, released)
  M.hotkeys[key] = hk
  M._handlers[key] = { pressed = pressed, released = released }   -- for tests (posted events don't fire hs.hotkey)
  return hk
end

function M.unbind(key)
  if key then
    if M.hotkeys[key] then M.hotkeys[key]:delete(); M.hotkeys[key] = nil; M._handlers[key] = nil end
  else
    for k, hk in pairs(M.hotkeys) do hk:delete(); M.hotkeys[k] = nil; M._handlers[k] = nil end
  end
end

return M
