"""The HTML report: one file, no internet needed, fonts and charts inside it"""

import base64
import json
import os
from html import escape

import numpy as np

from .scoring import STEADY, THRESHOLDS, WATCH, WORK
from .ui import ASSETS

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = [("Barlow", 400, "barlow-latin-400-normal.woff2"), ("Barlow", 600, "barlow-latin-600-normal.woff2"),
         ("Barlow Condensed", 600, "barlow-condensed-latin-600-normal.woff2"),
         ("Barlow Condensed", 700, "barlow-condensed-latin-700-normal.woff2")]
BAND_CLASS = {STEADY: "b-steady", WATCH: "b-watch", WORK: "b-work"}
SIDE = {"L": "Left", "R": "Right"}

# Crosshair and readout for the line charts. The tables carry the same facts without it.
SCRIPT = """
document.querySelectorAll('figure[data-chart]').forEach(function(f){
 var d=JSON.parse(f.dataset.chart),s=f.querySelector('svg'),v=s.viewBox.baseVal,
 line=s.querySelector('.cross'),tip=f.querySelector('.tip');
 function move(e){var b=s.getBoundingClientRect(),px=(e.clientX-b.left)/b.width*v.width,best=0,gap=1e9;
  d.px.forEach(function(x,i){var g=Math.abs(x-px);if(g<gap){gap=g;best=i}});
  line.setAttribute('x1',d.px[best]);line.setAttribute('x2',d.px[best]);line.style.opacity=1;
  tip.textContent='';[d.x[best]+' '+d.unit].concat(d.series.map(function(q){
   return q.name+': '+(q.y[best]===null?'not seen':q.y[best]+' '+d.yunit)})).forEach(function(t){
   var p=document.createElement('div');p.textContent=t;tip.appendChild(p)});
  tip.style.opacity=1;var left=d.px[best]/v.width*b.width;
  tip.style.left=Math.min(Math.max(0,left+12),b.width-tip.offsetWidth)+'px';}
 function out(){line.style.opacity=0;tip.style.opacity=0}
 s.addEventListener('pointermove',move);s.addEventListener('pointerdown',move);s.addEventListener('pointerleave',out)});
"""


def _band(label):
    return f'<span class="band {BAND_CLASS.get(label, "b-none")}"><i></i>{escape(label)}</span>'


def _num(value, digits=1):
    if value is None:
        return "not measured"
    text = f"{value:.{digits}f}"
    return text[1:] if text.strip("-0.") == "" and text.startswith("-") else text


def _unit(unit):
    return unit.replace("cm2", "cm²").replace("deg", "°")


def _text(sentence):
    return escape(sentence.replace(" deg", "°"))


def _with_unit(value, unit, digits=1):
    if value is None:
        return "not measured"
    unit = _unit(unit)
    gap = "" if unit[:1] in ("°", "%") else " "
    return f"{_num(value, digits)}{gap}{escape(unit)}"


# Charts, drawn in a small viewBox so the text stays readable on a phone

W, H, PAD_L, PAD_B, PAD_T = 380, 210, 34, 26, 12


def _ticks(low, high, count=4):
    span = max(high - low, 1e-6)
    step = 10 ** np.floor(np.log10(span / count))
    for m in (1, 2, 5, 10):
        if span / (step * m) <= count + 0.5:
            step *= m
            break
    first = np.ceil(low / step - 1e-9)
    return [float(i * step) + 0.0 for i in np.arange(first, np.floor(high / step + 1e-9) + 1)]


def _line_chart(caption, x, series, xunit, yunit, marks=(), dots=False):
    """series: [(name, css color, values)]. marks: [(x, label)] vertical lines."""
    known = [v for _, _, ys in series for v in ys if v is not None]
    if len(x) < 2 or not known:
        return ""
    low, high = min(known + [0]), max(known + [0])
    margin = max(0.08 * (high - low), 0.5)
    low, high = low - (margin if low < 0 else 0), high + margin
    x0, x1 = min(x), max(x)

    def px(v):
        return PAD_L + (v - x0) / (x1 - x0) * (W - PAD_L - 8)

    def py(v):
        return PAD_T + (high - v) / (high - low) * (H - PAD_T - PAD_B)

    out = []
    for tick in _ticks(low, high):
        heavy = ' stroke-width="1.5"' if tick == 0 else ""
        out.append(f'<line x1="{PAD_L}" x2="{W - 8}" y1="{py(tick):.1f}" y2="{py(tick):.1f}" stroke="var(--rule)"{heavy}/>'
                   f'<text x="{PAD_L - 6}" y="{py(tick) + 4:.1f}" text-anchor="end">{tick:g}</text>')
    for tick in _ticks(x0, x1, 5):
        out.append(f'<text x="{px(tick):.1f}" y="{H - 9}" text-anchor="middle">{tick:g}</text>')
    for i, (at, label) in enumerate(marks):
        if x0 <= at <= x1:
            out.append(f'<line x1="{px(at):.1f}" x2="{px(at):.1f}" y1="{PAD_T}" y2="{H - PAD_B}" stroke="var(--soft)"/>')
            if label:
                out.append(f'<text x="{px(at) + 4:.1f}" y="{PAD_T + 9}">{escape(label)}</text>')
    for name, color, ys in series:
        path, pen = [], "M"
        for a, b in zip(x, ys):
            if b is None:
                pen = "M"       # a gap stays a gap
                continue
            path.append(f"{pen}{px(a):.1f} {py(b):.1f}")
            pen = "L"
        out.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        if dots:
            out += [f'<circle cx="{px(a):.1f}" cy="{py(b):.1f}" r="4" fill="{color}" stroke="var(--paper)" stroke-width="1.5"/>'
                    for a, b in zip(x, ys) if b is not None]
    data = {"px": [round(px(v), 1) for v in x], "x": x, "unit": xunit, "yunit": _unit(yunit),
            "series": [{"name": n, "y": ys} for n, _, ys in series]}
    legend = "" if len(series) < 2 else "".join(
        f'<span class="key"><i style="background:{c}"></i>{escape(n)}</span>' for n, c, _ in series)
    return (f'<figure data-chart="{escape(json.dumps(data))}"><figcaption>{escape(caption)}</figcaption>{legend}'
            f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{escape(caption)}">{"".join(out)}'
            f'<line class="cross" y1="{PAD_T}" y2="{H - PAD_B}" stroke="var(--ink)" style="opacity:0"/></svg>'
            f'<div class="tip"></div></figure>')


def _sway_chart(chart, side):
    """Where the hips wandered, same scale both ways"""
    pts = [(a, b) for a, b in zip(chart["x"], chart["y"]) if a is not None and b is not None]
    if len(pts) < 2:
        return ""
    reach = max(2.0, max(max(abs(a), abs(b)) for a, b in pts)) * 1.1
    size, mid = 210, 105
    k = 95 / reach
    rings = [r for r in (1, 2, 5, 10, 20) if r <= reach][-2:]
    ring_svg = "".join(f'<circle cx="{mid}" cy="{mid}" r="{r * k:.1f}" fill="none" stroke="var(--rule)"/>'
                       f'<text x="{mid + 3}" y="{mid - r * k - 3:.1f}">{r} cm</text>' for r in rings)
    path = " ".join(f"{'M' if i == 0 else 'L'}{mid + a * k:.1f} {mid - b * k:.1f}" for i, (a, b) in enumerate(pts))
    hops = chart.get("hops") or []
    top = max(hops + [10]) * 1.15
    bars = ""
    for i, h in enumerate(hops[:6]):
        x, tall = 250 + i * 24, 140 * h / top
        bars += (f'<rect x="{x}" y="{180 - tall:.1f}" width="16" height="{tall:.1f}" rx="3" fill="var(--{side})"/>'
                 f'<text x="{x + 8}" y="{174 - tall:.1f}" text-anchor="middle">{h:.0f}</text>')
    if hops:
        bars += ('<line x1="244" x2="396" y1="180" y2="180" stroke="var(--rule)"/>'
                 '<text x="244" y="197">Each hop, hip rise in cm</text>')
    caption = "Where your hips wandered while balancing, seen from the front"
    return (f'<figure><figcaption>{caption}</figcaption><svg viewBox="0 0 400 {size}" role="img" aria-label="{caption}">'
            f'{ring_svg}<path d="{path}" fill="none" stroke="var(--{side})" stroke-width="1.5" stroke-linejoin="round"/>'
            f'{bars}</svg></figure>')


def _chart(result):
    chart = result.get("chart") or {}
    kind = chart.get("type")
    left, right = "var(--left)", "var(--right)"
    if kind == "landing":
        return _line_chart("Knee inward through the landing, degrees. Time is milliseconds from first contact.",
                           chart["t"], [("Left knee", left, chart["L"]), ("Right knee", right, chart["R"])],
                           "ms", "deg", [(0, "contact"), (chart["deepest"], "deepest")])
    if kind == "landings" and len(chart["at"]) > 1:
        numbers = list(range(1, len(chart["at"]) + 1))
        return _line_chart("Knee inward at each landing, degrees", numbers,
                           [("Left knee", left, chart["L"]), ("Right knee", right, chart["R"])],
                           "(landing)", "deg", dots=True)
    if kind == "reps":
        step = max(1, len(chart["t"]) // 240)
        color = {"L": left, "R": right}.get(result["side"], "var(--ink)")
        unit = "deg" if "degrees" in chart["label"] else "%"
        return _line_chart(f"{chart['label']}. Time in seconds; lines mark each counted rep." if chart["marks"]
                           else f"{chart['label']}. Time in seconds.",
                           chart["t"][::step], [(chart["label"].split(",")[0], color, chart["y"][::step])],
                           "s", unit, [(m, "") for m in chart["marks"]])
    if kind == "sway":
        return _sway_chart(chart, "left" if result["side"] == "L" else "right")
    return ""


# Sections

def _findings(findings):
    out = ['<section><h2>What stood out</h2>']
    if not findings["work"]:
        out.append("<p class='soft'>None of the measured scores reached the watching range.</p>")
    for f in findings["work"][:5]:
        caution = ("" if f["quality"] in ("good", "n/a")
                   else "<li>The recording wasn't clean, so treat this as a hint.</li>")
        evidence = "".join(f"<li>{_text(e)}</li>" for e in f["evidence"])
        out.append(f'<div class="finding"><div><h3>{escape(f["title"])}</h3>{_band(f["band"])}'
                   f'<ul>{evidence}{caution}</ul></div><p class="try"><b>Try this</b>{escape(f["try"])}</p></div>')
    extra = findings["work"][5:]
    if extra:
        out.append('<p class="good">Also in the watching range: '
                   + escape(", ".join(f["title"].lower() for f in extra)) + ".</p>")
    if findings["good"]:
        out.append('<p class="good"><b>Looked steady:</b> '
                   + escape(", ".join(g["title"].lower() for g in findings["good"])) + ".</p>")
    if findings["missing"]:
        out.append('<p class="good soft"><b>Not measured:</b> ' + escape(", ".join(m.lower() for m in findings["missing"]))
                   + ". These are left out of every score.</p>")
    return "".join(out) + "</section>"


def _metrics(profile):
    out = ['<section><h2>The 10 metrics</h2><p class="soft">0 to 100. Lower is steadier. Each one shows your worst side in your worst '
           "test, so a good result can't hide a bad one. The cut-offs are this app's own, not medical limits.</p>",
           '<div class="scale"><span></span><div><span style="display:block">Looks steady</span>'
           '<span style="display:block">Worth watching</span><span style="display:block">Work on this</span></div><span></span></div>']
    for m in profile["metrics"]:
        cls = BAND_CLASS.get(m["band"], "b-none")
        if m["tested"]:
            tip = f'{m["score"]:.0f} of 100, worst of {", ".join(m["sources"])}'
            bar = f'<div class="track {cls}" title="{escape(tip)}"><b style="left:{np.clip(m["score"], 2, 98):.1f}%"></b></div>'
            label = f'<span class="band {cls}"><i></i>{m["score"]:.0f}, {escape(m["band"].lower())}</span>'
        else:
            bar = '<div class="track none" title="Not measured"></div>'
            label = '<span class="band b-none"><i></i>Not measured</span>'
        out.append(f'<div class="metric"><span>{escape(m["name"])}</span>{bar}{label}</div>')
    return "".join(out) + "</section>"


def _pair_note(label, pair, hop):
    left, right = pair["L"], pair["R"]
    gap = abs(left - right)
    if label.startswith("Hop height") and hop and hop["lsi"] is not None:
        extra = f"The {hop['lower_side']} side reached {hop['lsi']:.0f}% of the other, ±{hop['error']:.0f}."
        return extra + (" Bigger than the measuring error." if hop["beyond_error"] else " Within the measuring error.")
    unit = _unit(pair["unit"])
    noise = pair.get("noise")
    if noise is None:
        return ""
    if gap <= noise:
        return f"{_with_unit(gap, unit)} apart. Within normal noise."
    side = "Left" if left > right else "Right"
    more = {"Knee": "moved inward more", "Hip": "side dropped more", "Bala": "swayed more", "Side": "reached further"}
    word = next((w for k, w in more.items() if label.startswith(k)), "was higher")
    return f"{side} {word}, by {_with_unit(gap, unit)}. Bigger than normal noise."


def _sides(profile):
    pairs = {k: v for k, v in profile["sides"].items() if v["L"] is not None or v["R"] is not None}
    if not pairs:
        return ""
    out = ['<section><h2>Left against right</h2><p class="soft">Each row has its own scale. For knees, more than 0 '
           'means inward and less than 0 means outward.</p><p><span class="key"><i class="l"></i>Left</span>'
           '<span class="key"><i class="r"></i>Right</span></p>']
    for label, pair in pairs.items():
        known = [pair[s] for s in "LR" if pair[s] is not None]
        low, high = min(known + [0.0]), max(known + [0.0])
        room = 0.12 * max(high - low, 1e-6)
        if label.startswith("Knee"):
            low, high = min(low, -5.0), max(high, 25.0)
            room = 1.0
        low, high = low - (room if low < 0 else 0), high + room

        def place(v):
            return 100 * (v - low) / (high - low)

        marks = f'<em style="left:{place(0):.1f}%"></em>'
        if len(known) == 2:
            a, b = sorted(place(v) for v in known)
            marks += f'<u style="left:{a:.1f}%;width:{b - a:.1f}%"></u>'
        for side, cls in (("L", "l"), ("R", "r")):
            if pair[side] is not None:
                marks += (f'<b class="{cls}" style="left:{place(pair[side]):.1f}%" '
                          f'title="{SIDE[side]}: {_with_unit(pair[side], pair["unit"])}"></b>')
        note = (_pair_note(label, pair, profile["hop"]) if len(known) == 2
                else "Only one side was measured, so there is nothing to compare.")
        values = f'Left {_with_unit(pair["L"], pair["unit"])}, right {_with_unit(pair["R"], pair["unit"])}'
        out.append(f'<div class="pair"><span>{escape(label)}</span><div class="rail">{marks}</div>'
                   f'<div class="vals">{values}<br><span class="soft">{escape(note)}</span></div></div>')
    return "".join(out) + "</section>"


def _tests(results):
    out = ["<section><h2>Test by test</h2>"]
    for r in results:
        rows = "".join(
            f'<tr><td>{escape(c["name"])}</td><td class="n">'
            + (_with_unit(c["value"], c["unit"]) if c["score"] is not None else escape("not measured: " + c["reason"]))
            + f'</td><td class="n">{"" if c["score"] is None else format(c["score"], ".0f")}</td>'
              f'<td class="n">{c["weight"]:.0%}</td></tr>' for c in r["components"])
        table = (f'<div class="scroll"><table><tr><th>Measured</th><th class="n">Value</th><th class="n">Score</th>'
                 f'<th class="n">Counts</th></tr>{rows}</table></div>' if rows else "")
        total = "" if r["total"] is None else (f'<span class="soft">{r["total"]:.0f} of 100 on average'
                                                 + (f', label set by {escape(r["band_from"].lower())}' if r["band_from"] else "")
                                                 + "</span>")
        flags = "".join(f"<li>{_text(f)}</li>" for f in r["flags"])
        out.append(f'<div class="test"><div class="testhead"><h3>{escape(r["name"])}</h3>{_band(r["band"])}{total}</div>'
                   f'<div><ul>{flags}</ul>{table}</div>{_chart(r)}</div>')
    return "".join(out) + "</section>"


def _spark(series):
    if len(series) < 2:
        return ""
    low, high = min(series), max(series)
    span = max(high - low, 1e-6)
    pts = [(4 + i * 82 / (len(series) - 1), 22 - 16 * (v - low) / span) for i, v in enumerate(series)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return (f'<svg viewBox="0 0 90 28" style="width:90px" aria-hidden="true"><polyline points="{line}" fill="none" '
            f'stroke="var(--soft)" stroke-width="1.5"/><circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="3.5" '
            f'fill="var(--ink)"/></svg>')


def _history(rows, score_rows, counts):
    comparable, older = counts
    out = ["<section><h2>Compared with your earlier sessions</h2>"]
    if not comparable:
        text = "This is your first session with this scoring, so there is nothing to compare yet. Do it again in a week or two."
        if older:
            text += (f" You have {older} older session{'s' if older > 1 else ''} from the first version of the app. "
                     "Those scores used different rules, so they aren't compared.")
        return "".join(out) + f"<p>{text}</p></section>"
    out.append("<p class='soft'>\"Usual\" is the middle of your last 5 sessions. A change only counts if it is bigger than "
               "the noise, which is how much this measurement moves on its own from day to day.</p>")
    body = ""
    for r in rows:
        if r["usual"] is None:
            continue
        verdict = f"<b>{escape(r['verdict'].capitalize())}</b>" if r["real"] else f"<span class='soft'>{escape(r['verdict'])}</span>"
        body += (f'<tr><td>{escape(r["label"])}, {SIDE[r["side"]].lower()}</td><td>{verdict}</td>'
                 f'<td class="n">{_with_unit(r["usual"], r["unit"])}</td><td class="n">{_with_unit(r["now"], r["unit"])}</td>'
                 f'<td class="n">±{_with_unit(r["noise"], r["unit"])}</td><td>{_spark(r["series"][-8:])}</td></tr>')
    if body:
        out.append('<div class="scroll wide"><table><tr><th>Measurement</th><th>Change</th><th class="n">Usual</th>'
                   f'<th class="n">Today</th><th class="n">Noise</th><th>Over time</th></tr>{body}</table></div>')
    moved = [r for r in score_rows if r["real"]]
    if moved:
        out.append("<p style='margin-top:18px'>Scores that moved by more than 15 points: "
                   + escape(", ".join(f"{r['label'].lower()} ({r['usual']:.0f} to {r['now']:.0f}, {r['verdict']})" for r in moved))
                   + ".</p>")
    if older:
        out.append(f"<p class='soft'>{older} older session(s) used different scoring rules and aren't compared.</p>")
    return "".join(out) + "</section>"


def _quality(results, meta):
    word = {"good": "Clean", "partial": "Usable", "poor": "Weak"}
    rows = "".join(
        f'<tr><td>{escape(r["name"])}</td><td>{word[r["quality"]]}</td><td class="n">{r["fps"]:.0f}</td>'
        f'<td class="n">{r["seen"]:.0%}</td><td>{escape(" ".join(r["quality_notes"]) or "Nothing to report.")}</td></tr>'
        for r in results)
    sides = "Videos don't get a left/right check. If a clip was mirrored, score it again with --mirrored." \
        if meta["source"] == "video" else {"confirmed": "You raised your left hand and the camera agreed, so left and right are the right way round.",
             "corrected": "Your camera mirrors its picture. This was spotted and fixed, so left and right are the right way round.",
             "not checked": "The left/right check was skipped. If your camera or video is mirrored, left and right are swapped.",
             }[meta["side_check"]]
    return ('<section><h2>How good the recording was</h2><div class="scroll wide"><table><tr><th>Test</th><th>Recording</th>'
            '<th class="n">Pictures a second</th><th class="n">Joints seen</th><th>Notes</th></tr>'
            f'{rows}</table></div><p style="margin-top:16px">{sides}</p></section>')


LIMITS = [
    "It doesn't predict injury, diagnose anything, or clear you to return to sport. I found no cut-off that does that reliably.",
    "\"Knee moving inward\" is what one camera sees from the front. It mixes hip turn, foot turn and knee movement, and isn't the true joint angle.",
    "The landing score uses the change from first contact to the deepest point, which Asaeda et al. (2024) found usable with this pose tracker in single-leg landings. The squat and tuck jump angles are compared with standing, which that study did not test.",
    "Trained raters see the same person's knee angle vary by about 8 to 9 degrees between days (Munro et al. 2012). Smaller changes may be nothing.",
    "Centimetres are estimates, scaled from an assumed leg length of {leg:.0f} cm.",
    "At 30 pictures a second, foot timing can't be read finer than about 33 milliseconds.",
    "Balance is the movement of your hips seen from the front. Swaying toward the camera can't be seen.",
    "Hop height is how far your hips rise from standing, including going up on your toes. It isn't a lab jump height.",
    "Forward lean and heel lift need a side view, so they aren't scored.",
]


def _limits(meta):
    items = "".join(f"<li>{escape(t.format(leg=meta['leg_cm']))}</li>" for t in LIMITS)
    rows = "".join(f'<tr><td>{escape(k.replace("_", " "))}</td><td class="n">{t.start:g}</td><td class="n">{t.full:g}</td>'
                   f'<td>{escape(_unit(t.unit))}</td><td>{escape(t.basis)}</td><td>{escape(t.why)}</td></tr>'
                   for k, t in THRESHOLDS.items())
    return (f'<section><h2>What this can\'t tell you</h2><ul class="limits">{items}</ul></section>'
            '<section><details><summary>Every scoring threshold and where it comes from</summary><div class="scroll wide"><table>'
            '<tr><th>Measure</th><th class="n">Score 0 at</th><th class="n">100 at</th><th>Unit</th><th>Basis</th><th>Why</th></tr>'
            f'{rows}</table></div></details></section>')


def render_report(results, profile, findings, meta, history=None):
    """The whole page as a string. history = (rows, score rows, (comparable, older))."""
    results = list(results)
    fonts = ""
    for family, weight, name in FONTS:
        with open(os.path.join(ASSETS, name), "rb") as handle:
            data = base64.b64encode(handle.read()).decode()
        fonts += (f'@font-face{{font-family:"{family}";font-weight:{weight};'
                  f'src:url(data:font/woff2;base64,{data}) format("woff2")}}')
    with open(os.path.join(HERE, "report.css"), encoding="utf-8") as handle:
        css = handle.read()
    overall = profile["composite"]
    if overall is None:
        score = '<div class="num" style="font-size:40px;line-height:1">No overall score</div><span>It needs at least 3 measured metrics.</span>'
    else:
        reason = profile["composite_band_from"]
        score = (f'<div class="num">{overall:.0f}</div><span>of 100, the average of {profile["tested_count"]} metrics. '
                 f'Lower is steadier.</span><span class="verdict">{profile["composite_band"]}'
                 + (f' because of: {escape(reason.lower())}' if reason else "") + "</span>")
    demo = ('<div class="demo"><div class="wrap">Demo. This is a simulated person with made-up numbers, not a real session.</div></div>'
            if meta["source"] == "demo" else "")
    source = {"camera": "Webcam session", "video": "Scored from video", "demo": "Simulated demo"}[meta["source"]]
    note = f"<span>{escape(meta['note'])}</span>" if meta.get("note") else ""
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>Movement report, {meta["when"]:%d %b %Y}</title><style>{fonts}{css}</style></head><body>{demo}'
        f'<header><div class="wrap"><div class="meta"><span>Movement screener</span><span>{meta["when"]:%A %d %B %Y, %H:%M}</span>'
        f'<span>{source}</span><span>{len(results)} test{"" if len(results) == 1 else "s"}</span>{note}</div>'
        f'<div class="top"><h1>{escape(findings["headline"])}</h1><div class="overall">{score}</div></div></div></header>'
        f'<main class="wrap">{_findings(findings)}{_metrics(profile)}{_sides(profile)}{_tests(results)}'
        f'{_history(*history) if history else ""}{_quality(results, meta)}{_limits(meta)}</main>'
        '<footer><div class="wrap">A training aid made by a student, not a medical device. Stop if something hurts, '
        f'and see a physio or doctor about pain.</div></footer><script>{SCRIPT}</script></body></html>')
