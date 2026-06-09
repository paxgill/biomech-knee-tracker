"""Session output: per-frame CSV, matplotlib reports, and terminal summaries."""

import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")            # headless backend — must precede the pyplot import
import matplotlib.pyplot as plt

from scoring import SAT_TRUNK, risk_color_label, risk_band

DISCLAIMER = ("This is a movement screening tool for self-tracking and training "
              "feedback. It is not a medical diagnosis or a validated injury predictor.")

CSV_COLUMNS = ["timestamp_ms", "left_FPPA", "right_FPPA", "trunk_lean", "hip_y",
               "left_knee_x", "right_knee_x", "left_ankle_y", "right_ankle_y",
               "delta_FPPA_left", "delta_FPPA_right"]


def save_csv(window, risk, path):
    """One row per landing-window frame, plus the per-leg valgus deltas."""
    delta_left, delta_right = risk["delta_FPPA_left"], risk["delta_FPPA_right"]
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for frame in window:
            writer.writerow([
                frame["timestamp_ms"],
                f"{frame['left_FPPA']:.3f}", f"{frame['right_FPPA']:.3f}",
                f"{frame['trunk_lean']:.3f}", f"{frame['hip_y']:.3f}",
                f"{frame['left_knee_x']:.3f}", f"{frame['right_knee_x']:.3f}",
                f"{frame['left_ankle_y']:.3f}", f"{frame['right_ankle_y']:.3f}",
                f"{delta_left:.3f}", f"{delta_right:.3f}",
            ])
    print(f"CSV saved:    {path}")


def save_report(window, peak_idx, risk, path):
    """Three stacked panels: FPPA traces, trunk lean, and the component bars."""
    start = window[0]["timestamp_ms"]
    times = [f["timestamp_ms"] - start for f in window]
    left_fppa = [f["left_FPPA"] for f in window]
    right_fppa = [f["right_FPPA"] for f in window]
    trunk = [abs(f["trunk_lean"]) for f in window]
    peak_time = window[peak_idx]["timestamp_ms"] - start

    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(10, 11))
    band = risk_color_label(risk["total"])[1]
    fig.suptitle(f"Landing Report  -  Risk {risk['total']:.0f}/100 ({band})",
                 fontsize=14, fontweight="bold")

    axes[0].plot(times, left_fppa, color="#4fc3f7", marker="o", ms=3, label="Left FPPA")
    axes[0].plot(times, right_fppa, color="#f48fb1", marker="o", ms=3, label="Right FPPA")
    axes[0].axvline(0, color="white", ls="--", lw=1.5, label="Initial contact")
    axes[0].axvline(peak_time, color="#ffd54f", ls=":", lw=1.5, label="Peak flexion")
    axes[0].set_ylabel("FPPA (deg)")
    axes[0].set_title("Knee FPPA over landing window")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(times, trunk, color="#ffb74d", marker="o", ms=3)
    axes[1].axvline(0, color="white", ls="--", lw=1.5, label="Initial contact")
    axes[1].axhline(SAT_TRUNK, color="#ef5350", ls=":", lw=1,
                    label=f"saturation ({SAT_TRUNK:.0f} deg)")
    axes[1].set_ylabel("Trunk lean (deg)")
    axes[1].set_xlabel("Time since IC (ms)")
    axes[1].set_title("Trunk lateral lean")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.25)

    names = [c[0] for c in risk["components"]]
    values = [c[1] for c in risk["components"]]
    colors = ["#46c84b" if v < 30 else ("#f4a020" if v <= 60 else "#ef4444")
              for v in values]
    positions = np.arange(len(names))
    axes[2].barh(positions, values, color=colors)
    axes[2].set_yticks(positions)
    axes[2].set_yticklabels(names)
    axes[2].set_xlim(0, 100)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Normalized component (0-100)")
    axes[2].set_title("Risk component breakdown")
    for pos, (name, value, weight) in zip(positions, risk["components"]):
        axes[2].text(min(value + 2, 90), pos, f"{value:.0f}  (w{int(weight * 100)}%)",
                     va="center", fontsize=8)
    axes[2].grid(alpha=0.25, axis="x")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Report saved: {path}")


def print_summary(risk):
    """Terminal recap of the dominant factor and the headline metrics."""
    dominant = max(((name, value * weight) for name, value, weight in risk["components"]),
                   key=lambda item: item[1])[0]
    print()
    print("=" * 54)
    print("  LANDING SUMMARY")
    print("=" * 54)
    print(f"  Total risk score:   {risk['total']:.0f}/100  "
          f"({risk_color_label(risk['total'])[1]})")
    print(f"  Dominant factor:    {dominant}")
    print(f"  Peak valgus L/R:    {risk['delta_FPPA_left']:.1f} / "
          f"{risk['delta_FPPA_right']:.1f} deg excursion")
    print(f"  Trunk lean max:     {risk['trunk_max']:.1f} deg")
    print(f"  Landing asymmetry:  {risk['asym_ms']:.0f} ms "
          f"({risk['lead']} foot first)")
    print(f"  Wobble SD L/R:      {risk['wobble_left']:.3f} / "
          f"{risk['wobble_right']:.3f} (normalized)")
    print("=" * 54)


# --------------------------------------------------------------------------- #
# Combined movement-health profile (all stations)
# --------------------------------------------------------------------------- #
def _band_color(score):
    if score is None:
        return "#777777"
    if score < 30:
        return "#46c84b"
    if score <= 60:
        return "#f4a020"
    return "#ef4444"


def _draw_radar(ax, metrics):
    names = [m["name"] + ("" if m["tested"] else " *") for m in metrics]
    values = [m["score"] if m["tested"] else 0.0 for m in metrics]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)

    ring = np.linspace(0, 2 * np.pi, 120)
    for low, high, color in [(0, 30, "#1f6f2f"), (30, 60, "#6f5f1f"), (60, 100, "#6f2020")]:
        ax.fill_between(ring, low, high, color=color, alpha=0.35, linewidth=0)

    loop_angles = np.concatenate([angles, angles[:1]])
    loop_values = values + values[:1]
    ax.plot(loop_angles, loop_values, color="#4fc3f7", linewidth=2)
    ax.fill(loop_angles, loop_values, color="#4fc3f7", alpha=0.25)

    ax.set_xticks(angles)
    ax.set_xticklabels(names, fontsize=7)
    ax.set_yticks([30, 60, 90])
    ax.set_ylim(0, 100)
    ax.set_title("Movement profile (0-100, * = not tested)", fontsize=10)


def _draw_metric_bars(ax, metrics):
    y = np.arange(len(metrics))
    values = [m["score"] if m["tested"] else 0.0 for m in metrics]
    colors = [_band_color(m["score"] if m["tested"] else None) for m in metrics]
    ax.barh(y, values, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels([m["name"] for m in metrics], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_title("Per-metric scores", fontsize=10)
    for pos, metric in zip(y, metrics):
        label = f"{metric['score']:.0f}" if metric["tested"] else "n/t"
        ax.text(min((metric["score"] if metric["tested"] else 0) + 2, 92), pos,
                label, va="center", fontsize=8)
    ax.grid(alpha=0.25, axis="x")


def _draw_asymmetry(ax, asymmetry):
    pairs = {k: v for k, v in asymmetry.items() if v[0] is not None and v[1] is not None}
    if not pairs:
        ax.text(0.5, 0.5, "No bilateral (L/R) data captured", ha="center", va="center",
                transform=ax.transAxes, color="#aaaaaa")
        ax.set_axis_off()
        return
    labels = list(pairs.keys())
    x = np.arange(len(labels))
    width = 0.35
    ax.bar(x - width / 2, [pairs[k][0] for k in labels], width, label="Left", color="#4fc3f7")
    ax.bar(x + width / 2, [pairs[k][1] for k in labels], width, label="Right", color="#f48fb1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_title("Left vs right asymmetry", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")


def save_combined_profile(profile, path):
    """Radar + per-metric bars + L/R asymmetry panel as one PNG."""
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(13, 12))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 0.85])
    composite = profile["composite"]
    headline = f"{composite:.0f}/100 ({profile['composite_band']})" if composite is not None else "n/a"
    fig.suptitle(f"Movement Health Profile     Composite: {headline}",
                 fontsize=16, fontweight="bold")

    _draw_radar(fig.add_subplot(grid[0, 0], polar=True), profile["metrics"])
    _draw_metric_bars(fig.add_subplot(grid[0, 1]), profile["metrics"])
    _draw_asymmetry(fig.add_subplot(grid[1, :]), profile["asymmetry"])

    fig.text(0.5, 0.015, DISCLAIMER, ha="center", fontsize=8, color="#bbbbbb", wrap=True)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Profile saved: {path}")


def save_master_csv(profile, path):
    """One row per metric plus a composite row."""
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric_name", "raw_value", "normalized_score", "band",
                         "source_stations", "capture_quality"])
        for metric in profile["metrics"]:
            score = "" if metric["score"] is None else f"{metric['score']:.1f}"
            writer.writerow([metric["name"], score, score, metric["band"],
                             "; ".join(metric["sources"]), metric["quality"]])
        composite = profile["composite"]
        writer.writerow(["COMPOSITE", "" if composite is None else f"{composite:.1f}",
                         "" if composite is None else f"{composite:.1f}",
                         profile["composite_band"], "all tested metrics", ""])
    print(f"Master CSV:    {path}")


def save_records_csv(records, path):
    """Dump a station's raw per-frame records (sorted columns) to CSV."""
    if not records:
        return
    columns = sorted(records[0].keys())
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for record in records:
            writer.writerow([record.get(col, "") for col in columns])
    print(f"Station CSV:   {path}")


def print_profile_summary(profile, stations_attempted):
    """The MOVEMENT HEALTH PROFILE terminal block."""
    composite = profile["composite"]
    tested = [m for m in profile["metrics"] if m["tested"]]
    top = sorted(tested, key=lambda m: m["score"], reverse=True)[:3]

    print()
    print("=" * 56)
    print("  MOVEMENT HEALTH PROFILE")
    print("=" * 56)
    headline = f"{composite:.0f}/100 ({profile['composite_band']})" if composite is not None else "n/a"
    print(f"  Composite score:   {headline}")
    print("  Top flagged domains:")
    for rank, metric in enumerate(top, 1):
        print(f"    {rank}. {metric['name']}: {metric['score']:.0f} ({metric['band']})")
    stations = profile["stations"]
    print(f"  Stations tested: {len(stations)}/{stations_attempted}")
    for name, quality in stations.items():
        print(f"    - {name}: {quality}")
    print(f"  Note: {DISCLAIMER}")
    print("=" * 56)
