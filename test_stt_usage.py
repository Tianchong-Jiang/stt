from __future__ import annotations

from datetime import datetime, timedelta
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import stat
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

import gemini_speech_to_terminal as gemini_stt
import stt_usage


def record(ts: datetime, **fields) -> dict:
    base = {"v": 1, "ts": ts.isoformat(), "req": "r1", "attempt": 1, "model": "gemini-3.8-flash",
            "tier_req": "standard", "tier": "standard", "status": "ok", "in": 4000, "out": 40, "thought": 60,
            "latency_s": 1.5}
    base.update(fields)
    return base


class UsageLogTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.log = self.dir / "state" / "usage.jsonl"
        self.audio = self.dir / "speech.wav"
        self.audio.write_bytes(b"RIFF")
        patcher = patch.object(gemini_stt, "USAGE_LOG", self.log)
        patcher.start()
        self.addCleanup(patcher.stop)

    def lines(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def fake_connection(self, status=200, body=None):
        connection = MagicMock()
        response = connection.getresponse.return_value
        response.status = status
        response.read.return_value = json.dumps(body or {
            "service_tier": "priority",
            "status": "completed",
            "usage": {"total_input_tokens": 4100, "total_output_tokens": 30,
                      "total_thought_tokens": 50, "total_tokens": 4180},
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "raw"}]}],
        }).encode()
        return connection

    def test_successful_call_logs_tokens_but_no_text(self):
        with (
            patch.object(gemini_stt.http.client, "HTTPSConnection", return_value=self.fake_connection()),
            patch.object(gemini_stt, "parse_transcript_response", return_value="secret transcript"),
        ):
            self.assertEqual("secret transcript", gemini_stt.call_gemini("key", "gemini-3.8-flash", "PROMPT", self.audio, 2048))
        (line,) = self.lines()
        self.assertEqual("ok", line["status"])
        self.assertEqual((4100, 30, 50, 4180), (line["in"], line["out"], line["thought"], line["total"]))
        self.assertEqual(("priority", "priority", 200), (line["tier_req"], line["tier"], line["http"]))
        raw = self.log.read_text()
        for forbidden in ("secret transcript", "PROMPT", "key\""):
            self.assertNotIn(forbidden, raw)
        self.assertEqual(0o600, stat.S_IMODE(self.log.stat().st_mode))

    def test_blocked_call_is_logged_and_still_raised(self):
        body = {"error": {"message": "Input blocked: This request was blocked by Gemini's filters."}}
        with patch.object(gemini_stt.http.client, "HTTPSConnection", return_value=self.fake_connection(400, body)):
            with self.assertRaises(gemini_stt.GeminiTransientError):
                gemini_stt.call_gemini("key", "gemini-3.8-flash", "p", self.audio, 2048)
        (line,) = self.lines()
        self.assertEqual(("blocked", 400), (line["status"], line["http"]))

    def test_retries_of_one_dictation_share_a_request_id(self):
        blocked = gemini_stt.GeminiTransientError("Gemini API HTTP 400 on gemini-3.8-flash: Input blocked")

        def fake(api_key, model, prompt, audio_path, max_output_tokens, rec):
            if model == "gemini-3.8-flash":
                raise blocked
            return "clean"

        with patch.object(gemini_stt, "_call_gemini", side_effect=fake):
            with gemini_stt.usage_request("bridge"):
                gemini_stt.call_gemini_with_fallback(
                    "key", ["gemini-3.8-flash", "gemini-3.5-flash"], "p", self.audio, 2048
                )
            gemini_stt.call_gemini_with_fallback("key", ["gemini-3.5-flash"], "p", self.audio, 2048)
        first, second, third = self.lines()
        self.assertEqual(first["req"], second["req"])
        self.assertNotEqual(first["req"], third["req"])
        self.assertEqual([1, 2, 1], [line["attempt"] for line in (first, second, third)])
        self.assertEqual(["blocked", "ok", "ok"], [line["status"] for line in (first, second, third)])
        self.assertEqual(["bridge", "bridge", "cli"], [line["src"] for line in (first, second, third)])

    def test_unwritable_log_never_breaks_transcription(self):
        with (
            patch.object(gemini_stt, "USAGE_LOG", self.dir / "speech.wav" / "not-a-dir.jsonl"),
            patch.object(gemini_stt, "_call_gemini", return_value="clean"),
        ):
            self.assertEqual("clean", gemini_stt.call_gemini("key", "m", "p", self.audio, 2048))

    def test_no_log_is_written_by_default(self):
        with patch.object(gemini_stt, "USAGE_LOG", None), patch.object(gemini_stt, "_call_gemini", return_value="x"):
            gemini_stt.call_gemini("key", "m", "p", self.audio, 2048)
        self.assertFalse(self.log.exists())

    def test_audio_length_for_wav_and_other_formats(self):
        wav_path = self.dir / "one-second.wav"
        with wave.open(str(wav_path), "wb") as wav:
            wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000)
            wav.writeframes(b"\0\0" * 16000)
        self.assertEqual(1.0, gemini_stt.audio_seconds(wav_path))
        with patch.object(gemini_stt.shutil, "which", return_value=None):
            self.assertIsNone(gemini_stt.audio_seconds(self.audio))
        sox = shutil.which("sox")
        if sox and shutil.which("soxi"):
            ogg = self.dir / "one-second.ogg"
            subprocess.run([sox, str(wav_path), "-C", "0", str(ogg)], check=True, capture_output=True)
            self.assertAlmostEqual(1.0, gemini_stt.audio_seconds(ogg), places=1)

    def test_ogg_is_always_sent_as_audio_ogg(self):
        for name in ("a.ogg", "a.OGG", "a.opus"):
            self.assertEqual("audio/ogg", gemini_stt.mime_type(Path(name)))
        self.assertEqual("audio/wav", gemini_stt.mime_type(Path("a.wav")))

    def test_failures_are_classified(self):
        for exc, expected in [
            (gemini_stt.GeminiTransientError("Gemini API HTTP 400 on m: Input blocked"), "blocked"),
            (gemini_stt.GeminiRequestError("Gemini API HTTP 429 on m: quota"), "http_429"),
            (gemini_stt.GeminiFormatError("spans 2 lines"), "format"),
            (gemini_stt.GeminiTransientError("Gemini API request failed on m after 5s: timed out"), "network"),
            (gemini_stt.GeminiRequestError("Gemini served m on standard; priority is required"), "tier_mismatch"),
        ]:
            with self.subTest(expected=expected):
                self.assertEqual(expected, gemini_stt.classify_failure(exc))


class UsageReportTest(unittest.TestCase):
    NOW = datetime(2026, 11, 28, 18, 0).astimezone()

    def records(self) -> list[dict]:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "usage.jsonl"
            rows = [
                record(self.NOW - timedelta(hours=1), req="a", status="blocked", http=400, **{"in": None}),
                record(self.NOW - timedelta(hours=1) + timedelta(seconds=2), req="a", attempt=2, model="gemini-3.5-flash"),
                record(self.NOW - timedelta(days=3), req="b"),
                record(self.NOW - timedelta(days=40), req="c", tier="priority"),
            ]
            for row in rows:
                if row.get("in") is None:
                    row.pop("in")
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\nnot json\n[1]\n")
            return stt_usage.load_records(path)

    def test_summary_counts_requests_calls_and_cost(self):
        summary = stt_usage.summarize(self.records(), self.NOW)
        today, week, everything = summary["windows"]["today"], summary["windows"]["7d"], summary["windows"]["all"]
        self.assertEqual((1, 2, 1), (today["requests"], today["calls"], today["requests_with_fallback"]))
        self.assertEqual({"ok": 1, "blocked": 1}, today["calls_by_status"])
        self.assertEqual(2, week["requests"])
        self.assertEqual(3, everything["requests"])
        one_call = (4000 * 0.75 + 100 * 3.75) / 1e6
        self.assertAlmostEqual(one_call, today["est_cost_usd"], places=4)
        self.assertAlmostEqual(one_call * (2 + 1.8), everything["est_cost_usd"], places=4)
        self.assertIn("gemini-3.5-flash", summary["models"])
        self.assertEqual(30, len(summary["daily"]))

    def test_blocked_and_http_errors_are_not_billed(self):
        ts = self.NOW
        for status in ("blocked", "http_500", "network", "cancelled"):
            rec = record(ts, status=status)
            rec["_ts"] = ts
            self.assertEqual(0.0, stt_usage.call_cost(rec))
        rec = record(ts, model="unknown-model")
        rec["_ts"] = ts
        self.assertIsNone(stt_usage.call_cost(rec))

    def test_since_parsing(self):
        self.assertEqual(self.NOW - timedelta(hours=24), stt_usage.parse_since("24h", self.NOW))
        self.assertEqual(self.NOW.replace(day=22, hour=0), stt_usage.parse_since("7d", self.NOW))
        self.assertEqual(datetime(2026, 11, 1).astimezone(), stt_usage.parse_since("2026-11-01", self.NOW))
        self.assertIsNone(stt_usage.parse_since(None, self.NOW))

    def test_renderers_escape_and_do_not_crash(self):
        records = self.records()
        records[-1]["model"] = "<script>x</script>"
        summary = stt_usage.summarize(records, self.NOW)
        page = stt_usage.render_html(summary)
        self.assertNotIn("<script>", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("Requests per day", stt_usage.render_html(stt_usage.summarize([], self.NOW)))
        self.assertIn("per model:", stt_usage.render_text(summary))

    def test_cli_json_and_url(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "usage.jsonl"
            log.write_text(json.dumps(record(datetime.now().astimezone())) + "\n")
            token = Path(directory) / "token"
            token.write_text("bridge-token\n")
            out = io.StringIO()
            with redirect_stdout(out):
                stt_usage.main(["--json", "--log", str(log)])
            self.assertEqual(1, json.loads(out.getvalue())["windows"]["today"]["calls"])
            out = io.StringIO()
            with redirect_stdout(out):
                stt_usage.main(["--url", "--token-file", str(token), "--port", "9000"])
            self.assertEqual(f"http://127.0.0.1:9000/usage?k={stt_usage.view_key('bridge-token')}", out.getvalue().strip())

    def test_view_key_is_stable_and_not_the_token(self):
        key = stt_usage.view_key("bridge-token")
        self.assertEqual(key, stt_usage.view_key("bridge-token"))
        self.assertNotEqual(key, stt_usage.view_key("other-token"))
        self.assertEqual(32, len(key))
        self.assertNotIn("bridge-token", key)

    def test_default_log_follows_environment(self):
        with patch.dict(os.environ, {"STT_USAGE_LOG": "/tmp/custom.jsonl"}):
            self.assertEqual(Path("/tmp/custom.jsonl"), stt_usage.default_usage_log())


if __name__ == "__main__":
    unittest.main()
