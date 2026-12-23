"""The report pictures: a one-page profile and the landing detail"""

import numpy as np
import matplotlib
matplotlib.use("Agg")            # has to come before the pyplot import
import matplotlib.pyplot as plt

from .scoring import THRESHOLDS, WATCH_FROM, WORK_FROM, STEADY, WATCH, WORK

DISCLAIMER = ("A movement screener for training feedback. Not a diagnosis, "
              "and it does not predict injury.")
INK, PAPER, MUTED, RULE = "#14231d", "#f5f8f5", "#5c7268", "#cfdad3"
LEFT, RIGHT = "#2f7fd1", "#c2528b"
COLORS = {STEADY: "#2f9e62", WATCH: "#d99a14", WORK: "#d4502c"}
STYLE = {"figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
         "axes.edgecolor": RULE, "grid.color": RULE, "axes.spines.top": False, "axes.spines.right": False,
         "font.size": 10}


def _values(series):
    return np.array([np.nan if v is None else v for v in series], dtype=float)


def _radar(ax, metrics):
    """Unmeasured metrics leave a gap in the outline, they are not drawn at 0"""
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    values = _values([m["score"] for m in metrics])
    ring = np.linspace(0, 2 * np.pi, 120)
    for low, high, shade in ((0, 30, .05), (30, 60, .10), (60, 100, .16)):
        ax.fill_between(ring, low, high, color=INK, alpha=shade, linewidth=0)
    ax.plot(np.append(angles, angles[0]), np.append(values, values[0]), color=LEFT, lw=2)
    ax.plot(angles, values, "o", color=LEFT, ms=7, mec=PAPER)
    ax.set_xticks(angles)
    ax.set_xticklabels([m["name"].replace(" ", "\n", 1) + ("" if m["tested"] else "\n(not measured)")
                        for m in metrics], fontsize=8)
    ax.tick_params(axis="x", pad=16)
    ax.set_yticks([30, 60])
    ax.set_yticklabels(["30", "60"], fontsize=7, color=MUTED)
    ax.set_ylim(0, 100)
    ax.set_title("Shape of today's session\n(closer to the middle is steadier)", fontsize=11, pad=30)


def _bars(ax, metrics):
    y = np.arange(len(metrics))
    ax.barh(y, np.nan_to_num(_values([m["score"] for m in metrics])), height=0.55,
            color=[COLORS.get(m["band"], RULE) for m in metrics])
    ax.set_yticks(y)
    ax.set_yticklabels([m["name"] for m in metrics])
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xticks([0, WATCH_FROM, WORK_FROM, 100])
    ax.tick_params(axis="y", length=0)
    for pos, m in zip(y, metrics):
        text = f"{m['score']:.0f}  {m['band']}" if m["tested"] else "Not measured"
        if m["tested"] and m["score"] > 62:
            ax.text(m["score"] - 2, pos, text, va="center", ha="right", fontsize=8.5, color="white")
        else:
            ax.text((m["score"] or 0) + 2, pos, text, va="center", fontsize=8.5,
                    color=INK if m["tested"] else MUTED)
    ax.set_title("The 10 metrics (0 to 100, lower is steadier)", fontsize=11)


def _sides(fig, spec, panel):
    pairs = [(k, v) for k, v in panel.items() if v["L"] is not None and v["R"] is not None]
    if not pairs:
        ax = fig.add_subplot(spec)
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No left and right pair was measured", ha="center", color=MUTED)
        return
    # each measure keeps its own axis, since degrees and centimetres don't share one
    grid = spec.subgridspec(1, len(pairs), wspace=0.6)
    for i, (label, pair) in enumerate(pairs):
        ax = fig.add_subplot(grid[0, i])
        bars = ax.bar([0, 1], [pair["L"], pair["R"]], width=0.6, color=[LEFT, RIGHT])
        ax.bar_label(bars, fmt="%.1f", fontsize=8.5, padding=2)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.margins(y=0.2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Left", "Right"])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(label.replace(", ", "\n").replace(" (", "\n(") + f"\n{pair.get('unit', '')}", fontsize=8.5)


def save_profile_image(profile, path, demo=False):
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(14, 11.5))
        grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 0.7], hspace=0.42, wspace=0.42,
                                left=0.07, right=0.97, top=0.80, bottom=0.08)
        overall = profile["composite"]
        why = f" because of {profile['composite_band_from'].lower()}" if profile["composite_band_from"] else ""
        head = (f"{overall:.0f} of 100 on average, {profile['composite_band'].lower()}{why}" if overall is not None
                else "no overall score, fewer than 3 metrics measured")
        fig.suptitle("Movement profile" + ("  (simulated demo data)" if demo else ""),
                     fontsize=20, fontweight="bold", x=0.05, ha="left", y=0.965)
        fig.text(0.05, 0.915, f"{head}. {profile['tested_count']} of 10 metrics measured.", fontsize=12, color=MUTED)
        _radar(fig.add_subplot(grid[0, 0], polar=True), profile["metrics"])
        _bars(fig.add_subplot(grid[0, 1]), profile["metrics"])
        _sides(fig, grid[1, :], profile["sides"])
        fig.text(0.05, 0.02, DISCLAIMER, fontsize=9, color=MUTED)
        fig.savefig(path, dpi=110)
        plt.close(fig)


def save_landing_image(result, path):
    """Knee angle and trunk lean through the landing, with the score bars"""
    chart = result["chart"]
    if chart.get("type") != "landing":
        return False
    t = _values(chart["t"])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(9, 10.5), height_ratios=[1.2, 1, 0.9])
        total = "not measured" if result["total"] is None else f"{result['total']:.0f} of 100, {result['band'].lower()}"
        which = f" (curves: landing {chart['number']} of {chart['of']})" if chart.get("of", 1) > 1 else ""
        fig.suptitle(f"Jump landing: {total}{which}", fontsize=15, fontweight="bold", x=0.07, ha="left")
        axes[0].plot(t, _values(chart["L"]), color=LEFT, lw=2, label="Left knee")
        axes[0].plot(t, _values(chart["R"]), color=RIGHT, lw=2, label="Right knee")
        axes[0].set_ylabel("Knee inward (deg)")
        axes[1].plot(t, _values(chart["trunk"]), color=INK, lw=2, label="Side lean")
        axes[1].axhline(THRESHOLDS["trunk"].full, color=MUTED, lw=1, label="Scores 100 here")
        axes[1].set_ylabel("Trunk lean (deg)")
        axes[1].set_xlabel("Milliseconds since first contact")
        axes[1].set_ylim(top=max(27, axes[1].get_ylim()[1]))
        for ax in axes[:2]:
            ax.axvline(0, color=INK, lw=1)
            ax.axvline(chart["deepest"], color=MUTED, lw=1)
            ax.grid(alpha=0.6, axis="y")
            ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        top = axes[0].get_ylim()[1]
        axes[0].text(6, top, "first contact", fontsize=8, color=MUTED, va="bottom")
        axes[0].text(chart["deepest"] + 6, top, "deepest", fontsize=8, color=MUTED, va="bottom")
        parts = result["components"]
        y = np.arange(len(parts))
        axes[2].barh(y, [c["score"] or 0 for c in parts], height=0.5, color=LEFT)
        axes[2].set_yticks(y)
        axes[2].set_yticklabels([c["name"] for c in parts])
        axes[2].invert_yaxis()
        axes[2].set_xlim(0, 115)
        for pos, c in zip(y, parts):
            text = "not measured" if c["score"] is None else f"{c['score']:.0f}  (counts {c['weight']:.0%})"
            axes[2].text((c["score"] or 0) + 2, pos, text, va="center", fontsize=8.5)
        axes[2].set_title("What went into the score", fontsize=10, loc="left")
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(path, dpi=120)
        plt.close(fig)
    return True
