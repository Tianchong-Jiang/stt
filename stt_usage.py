#!/usr/bin/env python3
"""Usage, latency and estimated-cost report for Gemini STT (stdlib only).

Reads the append-only JSONL usage log written by gemini_speech_to_terminal.call_gemini when
STT_USAGE_LOG or the bridge's --usage-log is set (one line per Gemini call: timestamp, model, tier,
outcome, token counts, latency; never transcript text, prompt, screen context or keys).

  gemini-stt-usage                 text report (today / 7d / 30d, per day, per model)
  gemini-stt-usage --since 7d      restrict the per-day/per-model tables (Nd, Nh, or YYYY-MM-DD)
  gemini-stt-usage --json          machine-readable summary
  gemini-stt-usage --url           print the bridge /usage page URL (contains a read-only view key)
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import hashlib
import hmac
import html
import json
import math
import os
from pathlib import Path
import re
import sys

SUGGESTED_USAGE_LOG = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "gemini-stt/usage.jsonl"
DEFAULT_TOKEN_FILE = Path(__file__).resolve().with_name(".stt_bridge_token")
DEFAULT_PORT = 8765


def default_usage_log() -> Path:
    return Path(os.environ.get("STT_USAGE_LOG") or SUGGESTED_USAGE_LOG).expanduser()


PRICING_URL = "https://ai.google.dev/gemini-api/docs/pricing"  # 301 -> https://aistudio.google.com/docs/pricing
PRICE_CHANGE = date(2027, 1, 1)
# Estimates only. USD per 1M tokens, Standard tier, from PRICING_URL on 2026-11-28; update when prices change.
# Output price includes thinking tokens. (input, output) before PRICE_CHANGE, (input, output) from PRICE_CHANGE.
PRICES: dict[str, tuple[tuple[float, float], tuple[float, float], str]] = {
    "gemini-3.8-flash": ((0.75, 3.75), (1.50, 7.50), "pricing page"),
    "gemini-3.6-flash": ((0.75, 3.75), (1.50, 7.50), "pricing page"),
    # Not listed on the pricing page; assumed to bill like the closest listed model.
    "gemini-3.5-flash": ((0.75, 3.75), (1.50, 7.50), "assumed = 3.6-flash (not listed)"),
    "gemini-3.7-flash": ((0.75, 3.75), (1.50, 7.50), "assumed = 3.8-flash (not listed)"),
    "gemini-3.5-flash-lite": ((0.30, 2.50), (0.30, 2.50), "pricing page"),
    # Audio input is $1.00 for this model; a dictation prompt is mostly text tokens, so the text price is used.
    "gemini-3-flash-preview": ((0.50, 3.00), (0.50, 3.00), "pricing page (text input price)"),
}
TIER_MULTIPLIER = {"standard": 1.0, "priority": 1.8, "flex": 0.5, "batch": 0.5}
# Per https://aistudio.google.com/docs/billing HTTP 4xx/5xx errors are not billed ("Input blocked" is HTTP 400).
UNBILLED_STATUSES = ("blocked", "network", "cancelled")


# ---------------------------------------------------------------- loading
def parse_ts(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value).astimezone()
    except (TypeError, ValueError):
        return None


def load_records(path: Path) -> list[dict]:
    records = []
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                ts = parse_ts(rec.get("ts"))
                if ts is None:
                    continue
                rec["_ts"] = ts
                records.append(rec)
    except FileNotFoundError:
        pass
    records.sort(key=lambda r: r["_ts"])
    return records


def parse_since(value: str | None, now: datetime) -> datetime | None:
    if not value:
        return None
    m = re.fullmatch(r"(\d+)([dh])", value.strip())
    if m:
        n = int(m.group(1))
        if m.group(2) == "h":
            return now - timedelta(hours=n)
        return (now - timedelta(days=n - 1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return datetime.fromisoformat(value).astimezone()


# ---------------------------------------------------------------- pricing
def price(model: str, day: date) -> tuple[float, float, str] | None:
    entry = PRICES.get(model)
    if entry is None:
        return None
    pin, pout = entry[1] if day >= PRICE_CHANGE else entry[0]
    return pin, pout, entry[2]


def call_cost(rec: dict, day: date | None = None) -> float | None:
    """Estimated USD for one call; 0 for unbilled failures; None if the model is unpriced."""
    if rec.get("status") in UNBILLED_STATUSES or str(rec.get("status", "")).startswith("http_"):
        return 0.0
    if "in" not in rec:
        return 0.0
    p = price(rec.get("model", ""), day or rec["_ts"].date())
    if p is None:
        return None
    mult = TIER_MULTIPLIER.get(rec.get("tier") or rec.get("tier_req") or "standard", 1.0)
    out = (rec.get("out") or 0) + (rec.get("thought") or 0)
    return (rec["in"] * p[0] + out * p[1]) / 1e6 * mult


# ---------------------------------------------------------------- aggregation
def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return round(values[lo] + (values[hi] - values[lo]) * (k - lo), 3)


def aggregate(records: list[dict]) -> dict:
    calls = len(records)
    status: dict[str, int] = {}
    tok = {"in": 0, "out": 0, "thought": 0}
    cost, unpriced = 0.0, 0
    ok_lat = []
    reqs: dict[str, list[dict]] = {}
    for r in records:
        st = r.get("status", "?")
        status[st] = status.get(st, 0) + 1
        for k in tok:
            tok[k] += r.get(k) or 0
        c = call_cost(r)
        if c is None:
            unpriced += 1
        else:
            cost += c
        if st == "ok" and isinstance(r.get("latency_s"), (int, float)):
            ok_lat.append(r["latency_s"])
        reqs.setdefault(r.get("req", id(r)), []).append(r)
    e2e, ok_req, multi = [], 0, 0
    for group in reqs.values():
        if any(g.get("status") == "ok" for g in group):
            ok_req += 1
        if len(group) > 1:
            multi += 1
        start = min(g["_ts"] for g in group)
        end = max(g["_ts"].timestamp() + (g.get("latency_s") or 0) for g in group)
        if group[-1].get("status") == "ok":
            e2e.append(end - start.timestamp())
    n_req = len(reqs)
    return {
        "requests": n_req,
        "requests_ok": ok_req,
        "requests_failed": n_req - ok_req,
        "requests_with_fallback": multi,
        "request_error_rate": round((n_req - ok_req) / n_req, 4) if n_req else None,
        "calls": calls,
        "calls_by_status": dict(sorted(status.items(), key=lambda kv: -kv[1])),
        "blocked_rate": round(status.get("blocked", 0) / calls, 4) if calls else None,
        "tokens": tok,
        "est_cost_usd": round(cost, 4),
        "unpriced_calls": unpriced,
        "latency_call_ok_s": {"p50": pct(ok_lat, 0.5), "p90": pct(ok_lat, 0.9)},
        "latency_request_s": {"p50": pct(e2e, 0.5), "p90": pct(e2e, 0.9)},
    }


def summarize(records: list[dict], now: datetime | None = None, since: datetime | None = None) -> dict:
    now = now or datetime.now().astimezone()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    windows = {
        "today": midnight,
        "7d": midnight - timedelta(days=6),
        "30d": midnight - timedelta(days=29),
        "all": datetime.min.replace(tzinfo=now.tzinfo),
    }
    out: dict = {"generated_at": now.isoformat(timespec="seconds"), "windows": {}}
    for name, start in windows.items():
        out["windows"][name] = aggregate([r for r in records if r["_ts"] >= start])
    since = since or windows["30d"]
    sel = [r for r in records if r["_ts"] >= since]
    out["since"] = since.isoformat(timespec="seconds")
    # per day (every day in range, including empty ones)
    days: list[dict] = []
    d = since.date()
    while d <= now.date():
        day_recs = [r for r in sel if r["_ts"].date() == d]
        a = aggregate(day_recs)
        days.append({
            "date": d.isoformat(), "requests": a["requests"], "requests_failed": a["requests_failed"],
            "calls": a["calls"], "ok": a["calls_by_status"].get("ok", 0), "blocked": a["calls_by_status"].get("blocked", 0),
            "errors": a["calls"] - a["calls_by_status"].get("ok", 0) - a["calls_by_status"].get("blocked", 0),
            "tokens": a["tokens"], "est_cost_usd": a["est_cost_usd"],
            "latency_call_ok_s": a["latency_call_ok_s"],
        })
        d += timedelta(days=1)
    out["daily"] = days
    models: dict[str, dict] = {}
    for m in sorted({r.get("model", "?") for r in sel}):
        a = aggregate([r for r in sel if r.get("model") == m])
        a["pricing"] = (PRICES.get(m) or (None, None, "unpriced"))[2]
        models[m] = a
    out["models"] = models
    # run-rate projection from the last 7 days at current and 2027 prices
    last7 = [r for r in records if r["_ts"] >= windows["7d"]]
    span_days, raw_span = 7.0, 0.0
    if last7:
        raw_span = (now - last7[0]["_ts"]).total_seconds() / 86400
        span_days = max(1.0, min(7.0, raw_span))
    cur = sum(call_cost(r) or 0 for r in last7)
    fut = sum(call_cost(r, PRICE_CHANGE) or 0 for r in last7)
    out["projection_30d_usd"] = {
        "basis_days": round(span_days, 2),
        "low_confidence": raw_span < 2,
        "at_current_prices": round(cur / span_days * 30, 2),
        "at_2027_prices": round(fut / span_days * 30, 2),
    }
    out["pricing"] = {
        "source": PRICING_URL,
        "fetched": "2026-11-28",
        "standard_usd_per_1m": {m: {"until_2026_12_31": v[0], "from_2027_01_01": v[1], "note": v[2]} for m, v in PRICES.items()},
        "notes": [
            "gemini-3.8-flash / 3.6-flash: input $0.75 -> $1.50, output $3.75 -> $7.50 per 1M tokens on 2027-01-01 (pricing page).",
            "Thinking tokens are billed at the output price; priority = 1.8x standard, flex/batch = 0.5x.",
            "HTTP 4xx/5xx (incl. 'Input blocked' HTTP 400) are not billed (https://aistudio.google.com/docs/billing).",
            "Estimate only; authoritative spend is in AI Studio / Cloud Billing (reported with a delay of hours).",
        ],
    }
    return out


# ---------------------------------------------------------------- view key (for the browser page)
def view_key(token: str) -> str:
    """Read-only key for /usage: derived from the bridge token, cannot be used to transcribe."""
    return hmac.new(token.encode(), b"stt-usage-view-v1", hashlib.sha256).hexdigest()[:32]


# ---------------------------------------------------------------- text output
def fmt_usd(x: float | None) -> str:
    return "-" if x is None else f"${x:,.4f}" if x < 1 else f"${x:,.2f}"


def fmt_s(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}s"


def fmt_k(n: int) -> str:
    return f"{n/1e6:.2f}M" if n >= 1e6 else f"{n/1e3:.1f}k" if n >= 1e3 else str(n)


def render_text(s: dict) -> str:
    L = [f"Gemini STT usage  (generated {s['generated_at']}; estimate, see --json pricing notes)"]
    L.append(f"{'window':<7}{'req':>6}{'fail':>6}{'calls':>7}{'blocked':>8}{'in':>9}{'out':>8}{'think':>7}{'cost':>10}{'p50':>7}{'p90':>7}")
    for name, a in s["windows"].items():
        L.append(
            f"{name:<7}{a['requests']:>6}{a['requests_failed']:>6}{a['calls']:>7}{a['calls_by_status'].get('blocked', 0):>8}"
            f"{fmt_k(a['tokens']['in']):>9}{fmt_k(a['tokens']['out']):>8}{fmt_k(a['tokens']['thought']):>7}"
            f"{fmt_usd(a['est_cost_usd']):>10}{fmt_s(a['latency_request_s']['p50']):>7}{fmt_s(a['latency_request_s']['p90']):>7}"
        )
    L.append("  (p50/p90 = Gemini request latency incl. retries and fallbacks; excludes recording, upload and paste)")
    p = s["projection_30d_usd"]
    L.append(f"30-day run rate (last {p['basis_days']}d{', LOW CONFIDENCE' if p['low_confidence'] else ''}): {fmt_usd(p['at_current_prices'])} now, {fmt_usd(p['at_2027_prices'])} at 2027-01-01 prices")
    L.append("")
    L.append(f"per day since {s['since'][:10]}:")
    L.append(f"  {'date':<11}{'req':>5}{'ok':>5}{'blk':>5}{'err':>5}{'in':>9}{'out':>8}{'cost':>10}{'p50':>7}{'p90':>7}")
    for d in s["daily"]:
        if not d["calls"]:
            continue
        L.append(
            f"  {d['date']:<11}{d['requests']:>5}{d['ok']:>5}{d['blocked']:>5}{d['errors']:>5}{fmt_k(d['tokens']['in']):>9}"
            f"{fmt_k(d['tokens']['out']):>8}{fmt_usd(d['est_cost_usd']):>10}{fmt_s(d['latency_call_ok_s']['p50']):>7}{fmt_s(d['latency_call_ok_s']['p90']):>7}"
        )
    if not any(d["calls"] for d in s["daily"]):
        L.append("  (no calls logged yet)")
    L.append("")
    L.append("per model:")
    for m, a in s["models"].items():
        st = " ".join(f"{k}={v}" for k, v in a["calls_by_status"].items())
        L.append(
            f"  {m:<24} calls={a['calls']:<5} {st}  in={fmt_k(a['tokens']['in'])} out={fmt_k(a['tokens']['out'])} "
            f"think={fmt_k(a['tokens']['thought'])} cost={fmt_usd(a['est_cost_usd'])} p50={fmt_s(a['latency_call_ok_s']['p50'])} "
            f"p90={fmt_s(a['latency_call_ok_s']['p90'])}  [{a['pricing']}]"
        )
    L.append("")
    L.append(f"prices: {PRICING_URL} (Standard; 3.8/3.6-flash double on 2027-01-01)")
    return "\n".join(L)


# ---------------------------------------------------------------- HTML page
def _bar_chart(days: list[dict], key: str, color: str, fmt, height: int = 120) -> str:
    n = max(1, len(days))
    w = 720
    bw = w / n
    vmax = max([d[key] for d in days] + [0]) or 1
    bars, labels = [], []
    for i, d in enumerate(days):
        v = d[key]
        h = (v / vmax) * (height - 18)
        x = i * bw + bw * 0.15
        title = html.escape(f"{d['date']}: {fmt(v)}")
        bars.append(f'<rect x="{x:.1f}" y="{height - h:.1f}" width="{bw * 0.7:.1f}" height="{h:.1f}" rx="2" fill="{color}"><title>{title}</title></rect>')
        if n <= 14 or i % max(1, n // 10) == 0 or i == n - 1:
            labels.append(f'<text x="{x + bw * 0.35:.1f}" y="{height + 14}" text-anchor="middle">{d["date"][5:]}</text>')
    return (f'<svg viewBox="0 -4 {w} {height + 22}" class="chart" role="img" aria-label="{key} per day">'
            f'<text x="0" y="8" class="axis">max {html.escape(fmt(vmax))}</text>'
            f'<line x1="0" x2="{w}" y1="{height}" y2="{height}" class="base"/>' + "".join(bars) + "".join(labels) + "</svg>")


def render_html(s: dict) -> str:
    """Self-contained page: no scripts, charts are server-rendered SVG (served with a strict CSP)."""
    e = html.escape

    def tile(label: str, a: dict) -> str:
        err = a["request_error_rate"]
        return (
            f'<div class="tile"><div class="lbl">{e(label)}</div>'
            f'<div class="big">{a["requests"]}<span> requests</span></div>'
            f'<div class="row"><span>Estimated cost</span><b>{e(fmt_usd(a["est_cost_usd"]))}</b></div>'
            f'<div class="row"><span>Input / output / thinking</span><b>{fmt_k(a["tokens"]["in"])} / {fmt_k(a["tokens"]["out"])} / {fmt_k(a["tokens"]["thought"])}</b></div>'
            f'<div class="row"><span>Latency p50 / p90</span><b>{e(fmt_s(a["latency_request_s"]["p50"]))} / {e(fmt_s(a["latency_request_s"]["p90"]))}</b></div>'
            f'<div class="row"><span>Failed requests · blocked calls</span><b>{"-" if err is None else f"{err*100:.1f}%"} · {a["calls_by_status"].get("blocked", 0)}</b></div>'
            "</div>"
        )

    w = s["windows"]
    days = [dict(d, cost=d["est_cost_usd"]) for d in s["daily"]]
    model_rows = "".join(
        f"<tr><td>{e(m)}</td><td>{a['calls']}</td><td>{a['calls_by_status'].get('ok', 0)}</td>"
        f"<td>{a['calls_by_status'].get('blocked', 0)}</td><td>{a['calls'] - a['calls_by_status'].get('ok', 0) - a['calls_by_status'].get('blocked', 0)}</td>"
        f"<td>{fmt_k(a['tokens']['in'])}</td><td>{fmt_k(a['tokens']['out'] + a['tokens']['thought'])}</td>"
        f"<td>{e(fmt_usd(a['est_cost_usd']))}</td><td>{e(fmt_s(a['latency_call_ok_s']['p50']))} / {e(fmt_s(a['latency_call_ok_s']['p90']))}</td>"
        f"<td class='muted'>{e(a['pricing'])}</td></tr>"
        for m, a in s["models"].items()
    ) or '<tr><td colspan="10" class="muted">No calls logged yet</td></tr>'
    total_calls = sum(a["calls"] for a in s["models"].values()) or 1
    mix = "".join(
        f'<div class="seg" style="flex:{a["calls"]};background:var(--c{i % 4})" title="{e(m)}: {a["calls"]}"></div>'
        for i, (m, a) in enumerate(s["models"].items())
    )
    mix_legend = " ".join(
        f'<span><i style="background:var(--c{i % 4})"></i>{e(m)} {a["calls"] * 100 / total_calls:.0f}%</span>'
        for i, (m, a) in enumerate(s["models"].items())
    )
    p = s["projection_30d_usd"]
    low = " (less than 2 days of data)" if p["low_confidence"] else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>STT usage</title>
<style>
:root{{--bg:#f7f7f5;--fg:#1d1d1f;--muted:#6e6e73;--card:#fff;--line:#e3e3e0;--c0:#3b6fd8;--c1:#d9822b;--c2:#2f9e6e;--c3:#a35bd6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151517;--fg:#ececee;--muted:#9a9aa2;--card:#1f1f22;--line:#333338;--c0:#6d9bff;--c1:#f0a35a;--c2:#4cc08f;--c3:#c38bf0}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
main{{max-width:960px;margin:0 auto;padding:20px 16px 48px}}
h1{{font-size:20px;margin:0 0 2px}} h2{{font-size:15px;margin:28px 0 10px}}
.muted{{color:var(--muted)}} a{{color:var(--c0)}} code{{font:12px ui-monospace,Menlo,monospace}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-top:16px}}
.tile,.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}}
.lbl{{color:var(--muted);font-size:12px}} .big{{font-size:28px;font-weight:600;margin:2px 0 8px}} .big span{{font-size:13px;color:var(--muted);font-weight:400}}
.row{{display:flex;justify-content:space-between;gap:8px;font-size:12.5px;padding:2px 0}} .row span{{color:var(--muted)}}
.chart{{width:100%;height:auto;font-size:10px;fill:var(--muted)}} .chart .base{{stroke:var(--line)}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}} th{{color:var(--muted);font-weight:500}}
.scroll{{overflow-x:auto}}
.mix{{display:flex;height:12px;border-radius:6px;overflow:hidden;margin:6px 0}} .mixl span{{margin-right:14px;font-size:12px}} .mixl i{{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}}
</style></head><body><main>
<h1>Speech-to-text usage</h1>
<div class="muted">gemini-stt-bridge · generated {e(s["generated_at"])} · costs are token-based estimates at Standard prices (<a href="{PRICING_URL}">pricing</a>); your Gemini billing page is authoritative</div>
<div class="tiles">{tile("Today", w["today"])}{tile("Last 7 days", w["7d"])}{tile("Last 30 days", w["30d"])}</div>
<div class="card" style="margin-top:12px"><div class="row"><span>30-day run rate from the last {p["basis_days"]} days{low}</span><b>{e(fmt_usd(p["at_current_prices"]))} now · {e(fmt_usd(p["at_2027_prices"]))} at {PRICE_CHANGE.isoformat()} prices</b></div></div>
<h2>Requests per day</h2><div class="card">{_bar_chart(days, "requests", "var(--c0)", lambda v: f"{v} requests")}</div>
<h2>Estimated cost per day</h2><div class="card">{_bar_chart(days, "cost", "var(--c1)", fmt_usd)}</div>
<h2>Models</h2><div class="card"><div class="mix">{mix}</div><div class="mixl">{mix_legend}</div>
<div class="scroll"><table><tr><th>Model</th><th>Calls</th><th>OK</th><th>Blocked</th><th>Other errors</th><th>Input</th><th>Output+thinking</th><th>Cost</th><th>p50 / p90</th><th>Pricing</th></tr>{model_rows}</table></div></div>
<p class="muted">One log line per Gemini call, without transcript text. JSON: <code>/usage.json</code>. "Blocked" = HTTP 400 Input blocked, which is not billed.</p>
</main></body></html>"""


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gemini-stt-usage", description="Gemini STT usage, latency and estimated cost")
    ap.add_argument("--json", action="store_true", help="print JSON")
    ap.add_argument("--since", help="range for per-day/per-model tables: 7d, 24h, or YYYY-MM-DD (default 30d)")
    ap.add_argument("--log", type=Path, default=None, help=f"usage JSONL (default: $STT_USAGE_LOG or {SUGGESTED_USAGE_LOG})")
    ap.add_argument("--url", action="store_true", help="print the bridge /usage page URL (with read-only view key)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="bridge port for --url")
    ap.add_argument("--token-file", type=Path, default=DEFAULT_TOKEN_FILE, help="bridge token file for --url")
    args = ap.parse_args(argv)
    if args.url:
        token = args.token_file.expanduser().read_text().strip()
        print(f"http://127.0.0.1:{args.port}/usage?k={view_key(token)}")
        return 0
    now = datetime.now().astimezone()
    records = load_records((args.log or default_usage_log()).expanduser())
    try:
        since = parse_since(args.since, now)
    except ValueError:
        ap.error(f"--since: expected Nd, Nh or YYYY-MM-DD, got {args.since!r}")
    s = summarize(records, now, since)
    print(json.dumps(s, ensure_ascii=False, indent=1) if args.json else render_text(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
