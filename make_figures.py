"""Generate all five publication-quality vector PDF figures from compact JSON summaries in results/.

Reads:
  results/tierra-followup.json
  results/tierra-followup2.json
  results/tierra-heredity.json
  results/tierra-unbiased-confirm.json
  results/figure-series.json

Writes:
  figures/fig1_mechanisms.pdf
  figures/fig2_sorting_plateau.pdf
  figures/fig3_why_plateau.pdf
  figures/fig4_remix_audit.pdf
  figures/fig5_two_simulators.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
RES = ROOT / "results"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9.8,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.6,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

C_PURPLE = "#6b3a99"
C_LAVENDER = "#9e70cc"
C_ORANGE = "#d95f02"
C_BLUE = "#2b7bba"
C_GREEN = "#2d8a4e"
C_TEAL = "#1b8a7a"
C_TEAL_LIGHT = "#6abfb2"
C_GRAY = "#666666"
C_CELL_GRAY = "#bdbdbd"
C_RED = "#c0392b"


def _draw_bot(ax, x, y, r=0.22, color=C_TEAL, pacman=True, angle=0.0, alpha=1.0, ls="-"):
    if pacman:
        p = Wedge((x, y), r, angle + 36, angle + 324, facecolor=color, edgecolor="#222222", lw=0.8, alpha=alpha, linestyle=ls, zorder=4)
    else:
        p = Circle((x, y), r, facecolor=color, edgecolor="#222222", lw=0.8, alpha=alpha, linestyle=ls, zorder=4)
    ax.add_patch(p)


def _draw_cells(ax, coords, colors, r=0.048, alpha=0.95):
    for (cx, cy), col in zip(coords, colors):
        ax.add_patch(Circle((cx, cy), r, facecolor=col, edgecolor="#444444", lw=0.35, alpha=alpha, zorder=3))


def _draw_pile(ax, cx, cy, colors, seed=0):
    rng = np.random.default_rng(seed)
    n = len(colors)
    pts = []
    rings = [(0.0, 0.0)]
    for ang in np.linspace(0, 2 * np.pi, 6, endpoint=False):
        rings.append((0.095 * np.cos(ang), 0.095 * np.sin(ang)))
    for ang in np.linspace(0.25, 2 * np.pi + 0.25, 11, endpoint=False):
        rings.append((0.185 * np.cos(ang), 0.185 * np.sin(ang)))
    for i in range(min(n, len(rings))):
        jx, jy = rng.uniform(-0.015, 0.015, 2)
        pts.append((cx + rings[i][0] + jx, cy + rings[i][1] + jy))
    _draw_cells(ax, pts, colors[: len(pts)], r=0.048)


def _arrow(ax, x0, y0, x1, y1, color="#555555", lw=1.1, ls="-", rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            connectionstyle=f"arc3,rad={rad}",
            color=color, lw=lw, linestyle=ls, zorder=5,
        )
    )


def fig1_mechanisms():
    """Fig 1: Visual comparison of kinematic replication and the three modeled inheritance mechanisms."""
    fig, axes = plt.subplots(4, 1, figsize=(6.65, 5.25), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.14, top=0.91, bottom=0.02, left=0.01, right=0.99)

    rows = [
        (
            "1. Kinematic replication",
            "(laboratory baseline)",
            "Sweeps loose cells into a compact pile",
            "Offspring round up;\nengineered shape not\nfaithfully reproduced",
        ),
        (
            "2. Explicit builder inheritance",
            "(imprint-builder, T0–T9 & U1–U4)",
            "Same physical assembly of loose cells",
            "Simulator copies builder's\ntraits directly at hatch",
        ),
        (
            "3. Passive recycling",
            "(write-back w = 1; dead bot sheds)",
            "Dead bots' cells diffuse & mix in pool",
            "Blended pile erases signal\n(h ≈ 0 in both simulators)",
        ),
        (
            "4. Active contact transfer",
            "(s' = s + k(b − s); blank dead cells)",
            "Living bot updates cells while sweeping",
            "Organism-level h emerges\nfrom local contact history",
        ),
    ]

    for idx, (ax, (t1, t2, mid_note, end_note)) in enumerate(zip(axes, rows)):
        ax.set_xlim(0, 11.4)
        ax.set_ylim(0, 1.55)
        ax.set_aspect("equal")
        ax.axis("off")

        bg = "#f6fbf9" if idx == 3 else ("#faf7fc" if idx == 1 else "#fafafa")
        ax.add_patch(FancyBboxPatch((0.05, 0.05), 11.30, 1.45, boxstyle="round,pad=0.02,rounding_size=0.10",
                                    facecolor=bg, edgecolor="#d8d8d8", lw=0.75, zorder=0))

        ax.text(0.26, 0.96, t1, fontsize=8.3, fontweight="bold", va="center", color="#111111")
        ax.text(0.26, 0.56, t2, fontsize=7.2, va="center", color="#555555")

        if idx == 0:
            _draw_bot(ax, 4.10, 0.80, r=0.25, color=C_TEAL, pacman=True)
            loose = [(4.52, 0.90), (4.68, 0.76), (4.58, 0.62), (4.82, 0.88), (4.90, 0.68), (4.48, 1.04)]
            _draw_cells(ax, loose, [C_CELL_GRAY] * len(loose), r=0.054)
            _arrow(ax, 5.15, 0.80, 5.82, 0.80)
            _draw_pile(ax, 6.35, 0.80, [C_CELL_GRAY] * 14, seed=1)
            _arrow(ax, 6.86, 0.80, 7.52, 0.80)
            _draw_bot(ax, 8.02, 0.80, r=0.24, color=C_CELL_GRAY, pacman=False)

        elif idx == 1:
            _draw_bot(ax, 4.10, 0.80, r=0.25, color=C_TEAL, pacman=True)
            loose = [(4.52, 0.90), (4.68, 0.76), (4.58, 0.62), (4.82, 0.88), (4.90, 0.68), (4.48, 1.04)]
            _draw_cells(ax, loose, [C_CELL_GRAY] * len(loose), r=0.054)
            _arrow(ax, 5.15, 0.80, 5.82, 0.80)
            _draw_pile(ax, 6.35, 0.80, [C_CELL_GRAY] * 14, seed=2)
            _arrow(ax, 6.86, 0.80, 7.52, 0.80)
            _draw_bot(ax, 8.02, 0.80, r=0.24, color=C_TEAL, pacman=False)
            _arrow(ax, 4.16, 1.09, 7.96, 1.09, color=C_PURPLE, lw=1.25, ls="--", rad=-0.08)
            ax.text(6.06, 1.37, "direct trait copy at hatch", fontsize=7.0, color=C_PURPLE, ha="center", va="center", style="italic")

        elif idx == 2:
            _draw_bot(ax, 4.04, 0.80, r=0.24, color=C_TEAL, pacman=False, alpha=0.42, ls="--")
            ax.text(4.04, 0.80, "×", fontsize=11, ha="center", va="center", color="#222222", fontweight="bold", zorder=6)
            mix_pts = [
                (4.48, 1.04), (4.64, 0.82), (4.52, 0.56), (4.80, 0.98), (4.92, 0.70),
                (4.74, 0.50), (5.04, 0.88), (5.00, 0.58), (4.38, 0.48),
            ]
            mix_cols = [C_TEAL, C_ORANGE, C_CELL_GRAY, C_CELL_GRAY, C_TEAL, C_ORANGE, C_CELL_GRAY, C_TEAL, C_ORANGE]
            _draw_cells(ax, mix_pts, mix_cols, r=0.054)
            _arrow(ax, 5.20, 0.80, 5.82, 0.80)
            pile_cols = [C_CELL_GRAY, C_TEAL, C_ORANGE, C_CELL_GRAY, C_CELL_GRAY, C_ORANGE, C_TEAL,
                         C_CELL_GRAY, C_ORANGE, C_CELL_GRAY, C_TEAL, C_CELL_GRAY, C_CELL_GRAY, C_ORANGE]
            _draw_pile(ax, 6.35, 0.80, pile_cols, seed=3)
            _arrow(ax, 6.86, 0.80, 7.52, 0.80)
            _draw_bot(ax, 8.02, 0.80, r=0.24, color="#b5aba5", pacman=False)

        elif idx == 3:
            _draw_bot(ax, 4.10, 0.80, r=0.25, color=C_TEAL, pacman=True)
            near_pts = [(4.46, 0.86), (4.56, 0.72), (4.66, 0.84), (4.50, 0.62), (4.78, 0.74)]
            far_pts = [(4.94, 0.98), (4.96, 0.56), (4.38, 1.08)]
            _draw_cells(ax, near_pts, [C_TEAL, C_TEAL, C_TEAL_LIGHT, C_TEAL, C_TEAL_LIGHT], r=0.054)
            _draw_cells(ax, far_pts, [C_CELL_GRAY, C_CELL_GRAY, C_ORANGE], r=0.054)
            _arrow(ax, 5.15, 0.80, 5.82, 0.80)
            pile_cols = [C_TEAL, C_TEAL, C_TEAL_LIGHT, C_TEAL, C_TEAL, C_TEAL_LIGHT, C_CELL_GRAY,
                         C_TEAL, C_TEAL_LIGHT, C_ORANGE, C_TEAL, C_CELL_GRAY, C_TEAL_LIGHT, C_TEAL]
            _draw_pile(ax, 6.35, 0.80, pile_cols, seed=4)
            _arrow(ax, 6.86, 0.80, 7.52, 0.80)
            _draw_bot(ax, 8.02, 0.80, r=0.24, color=C_TEAL_LIGHT, pacman=False)

        ax.text(5.80, 0.22, mid_note, fontsize=6.9, color="#444444", ha="center", va="center")
        ax.text(8.52, 0.80, end_note, fontsize=7.4, color="#222222", ha="left", va="center")

    fig.text(
        0.5, 0.955,
        "Color represents a heritable trait or neutral marker (teal = parent A, orange = other bots, grey = blank cells)",
        ha="center", va="center", fontsize=7.8, color="#333333", style="italic",
    )
    fig.savefig(FIG_DIR / "fig1_mechanisms.pdf")
    plt.close(fig)


def fig2_sorting_plateau():
    """Fig 2: T0-T9 explicit heredity — rapid sorting shift + plateau, and Price equation split."""
    d = json.loads((RES / "tierra-followup.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw={"width_ratios": [1.25, 1.0]})

    tenths = np.arange(1, 11)
    tr = d["t7"]["trajectories"]
    ax1.axhline(0, color="#aaaaaa", lw=0.8, ls=":")
    ax1.plot(tenths, tr["imprint-builder/m16"], "o-", ms=3.5, color=C_PURPLE, label="imprint-builder (mut 16)")
    ax1.plot(tenths, tr["imprint-builder/m48"], "s--", ms=3.0, color=C_LAVENDER, label="imprint-builder (mut 48)")
    ax1.plot(tenths, tr["imprint/m16"], "^-", ms=3.2, color=C_ORANGE, label="imprint, last toucher (mut 16)")
    ax1.plot(tenths, tr["none/m0"], "d:", ms=3.0, color=C_GRAY, label="no-inheritance control")
    ax1.axvspan(1, 3.2, color="#f0e8f8", alpha=0.5, zorder=0)
    ax1.text(2.1, 88, "sorting", ha="center", va="top", fontsize=7.8, color=C_PURPLE, style="italic")
    ax1.set_xlim(0.7, 10.3)
    ax1.set_ylim(-14, 95)
    ax1.set_xticks([1, 2, 4, 6, 8, 10])
    ax1.set_xlabel("Tenth of 200,000-step run")
    ax1.set_ylabel("Newborn speed above founders")
    ax1.set_title("(a) Pre-registered rerun (T7, n = 16)", loc="left", fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="center right", bbox_to_anchor=(1.0, 0.34))

    pr = d["price"]["imprint/m16"]
    cats = ["Founders\n(gen 1)", "Later\ncohorts"]
    x = np.arange(len(cats))
    w = 0.25
    chg = [pr["founders"]["change"]["mean"], pr["later"]["change"]["mean"]]
    chg_se = [pr["founders"]["change"]["se"], pr["later"]["change"]["se"]]
    sel = [pr["founders"]["selection"]["mean"], pr["later"]["selection"]["mean"]]
    sel_se = [pr["founders"]["selection"]["se"], pr["later"]["selection"]["se"]]
    trn = [pr["founders"]["transmission"]["mean"], pr["later"]["transmission"]["mean"]]
    trn_se = [pr["founders"]["transmission"]["se"], pr["later"]["transmission"]["se"]]

    ax2.axhline(0, color="#aaaaaa", lw=0.8)
    ax2.bar(x - w, chg, w, yerr=chg_se, capsize=2.5, color=C_PURPLE, label="Total change")
    ax2.bar(x, sel, w, yerr=sel_se, capsize=2.5, color=C_BLUE, label="Selection")
    ax2.bar(x + w, trn, w, yerr=trn_se, capsize=2.5, color=C_ORANGE, label="Transmission")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Speed change per cohort")
    ax2.set_ylim(-12, 62)
    ax2.set_title("(b) Price split (imprint, mut 16)", loc="left", fontweight="bold")
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig2_sorting_plateau.pdf")
    plt.close(fig)


def fig3_why_plateau():
    """Fig 3: Second follow-up U2 (clone climb), U3 (unbounded vs ceiling skill), U4 (switching world)."""
    d = json.loads((RES / "tierra-followup2.json").read_text())
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.7, 2.95))

    t0_10 = np.arange(0, 11)
    u2 = d["u2"]["speed"]
    ax1.plot(t0_10, u2["varied-m16"], "o--", ms=3.0, color=C_GRAY, label="varied (m16)")
    ax1.plot(t0_10, u2["clone-m48"], "-", color=C_ORANGE, label="clone (m48)")
    ax1.plot(t0_10, u2["clone-m16"], "o-", ms=3.0, color=C_PURPLE, label="clone (m16)")
    ax1.plot(t0_10, u2["clone-m4"], "-", color=C_BLUE, label="clone (m4)")
    ax1.plot(t0_10, u2["clone-m0"], ":", color="#999999", label="clone (m0)")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(45, 240)
    ax1.set_xticks([0, 2, 4, 6, 8, 10])
    ax1.set_xlabel("Tenth of 200k run", fontsize=9.6)
    ax1.set_ylabel("Mean newborn speed", fontsize=9.6)
    ax1.set_title("(a) U2: from a clone", loc="left", fontweight="bold", fontsize=10.2)
    ax1.tick_params(labelsize=8.6)
    ax1.legend(frameon=False, loc="center right", bbox_to_anchor=(1.01, 0.36), fontsize=7.6, handlelength=1.4)

    u3 = d["u3"]["skill"]
    u3r = d["u3"]["replication"]["skill"]
    ax2.axhline(0, color="#aaaaaa", lw=0.7, ls=":")
    ax2.plot(t0_10, u3["log-5"], "o-", ms=3.0, color=C_PURPLE, label="no ceiling ±5")
    ax2.plot(t0_10, u3r["log-5"], "--", color=C_LAVENDER, label="no ceiling ±5 (rep)")
    ax2.plot(t0_10, u3["ceiling-5"], "s-", ms=2.8, color=C_ORANGE, label="ceiling ±5")
    ax2.plot(t0_10, u3["log-1"], "-", color=C_BLUE, label="no ceiling ±1")
    ax2.plot(t0_10, u3["neutral"], ":", color=C_GRAY, label="neutral")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(-12, 98)
    ax2.set_xticks([0, 2, 4, 6, 8, 10])
    ax2.set_xlabel("Tenth of 400k run", fontsize=9.6)
    ax2.set_ylabel("Mean newborn skill", fontsize=9.6)
    ax2.set_title("(b) U3: trait ceiling", loc="left", fontweight="bold", fontsize=10.2)
    ax2.tick_params(labelsize=8.6)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.4, handlelength=1.4)

    u4 = d["u4"]["speed"]
    steps_k = np.linspace(5, 400, len(u4["switch-50k"]))
    for k in range(8):
        if k % 2 == 1:
            ax3.axvspan(k * 50, (k + 1) * 50, color="#f5e6e4", alpha=0.65, zorder=0)
    ax3.plot(steps_k, u4["constant"], "--", color=C_GRAY, lw=1.2, label="constant 375‰")
    ax3.plot(steps_k, u4["switch-25k"], "-", color=C_BLUE, lw=1.2, alpha=0.85, label="switch 25k")
    ax3.plot(steps_k, u4["switch-50k"], "-", color=C_RED, lw=1.5, label="switch 50k")
    ax3.set_xlim(0, 400)
    ax3.set_ylim(58, 250)
    ax3.set_xticks([0, 100, 200, 300, 400])
    ax3.set_xlabel("Steps (×1,000)", fontsize=9.6)
    ax3.set_ylabel("Mean newborn speed", fontsize=9.6)
    ax3.set_title("(c) U4: changing world", loc="left", fontweight="bold", fontsize=10.2)
    ax3.tick_params(labelsize=8.6)
    ax3.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", fontsize=7.6, handlelength=1.5)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG_DIR / "fig3_why_plateau.pdf")
    plt.close(fig)


def fig4_remix_audit():
    """Fig 4: How cross-simulator docking exposed Tierra's _remix upward-rounding bias & temporal confounding."""
    fs = json.loads((RES / "figure-series.json").read_text())
    unb = json.loads((RES / "tierra-unbiased-confirm.json").read_text())
    ua = unb["summary"]["arms"]

    labels = ["w=0\nbiased", "w=0.25\nbiased", "w=0.5\nbiased", "w=1.0\nbiased", "h=∞\nbiased", "w=1.0\nunbiased"]
    spd_m, spd_se, col_m, col_se = [], [], [], []
    for pref in ("q2c-w0.0", "q2c-w0.25", "q2c-w0.5", "q2c-w1.0", "q1-hNone"):
        entry = fs["m4_biased_climbs"][pref]
        spd_m.append(entry["speed"]["mean"]); spd_se.append(entry["speed"]["se"])
        col_m.append(entry["color"]["mean"]); col_se.append(entry["color"]["se"])
    spd_m.append(ua["q2c-w1.0"]["spd_climb"]["mean"]); spd_se.append(ua["q2c-w1.0"]["spd_climb"]["se"])
    col_m.append(ua["q2c-w1.0"]["col_climb"]["mean"]); col_se.append(ua["q2c-w1.0"]["col_climb"]["se"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.2])
    w = 0.35
    ax1.axhline(0, color="#aaaaaa", lw=0.8)
    ax1.bar(x - w / 2, spd_m, w, yerr=spd_se, capsize=2, color=C_PURPLE, label="Speed (selected)")
    ax1.bar(x + w / 2, col_m, w, yerr=col_se, capsize=2, color=C_BLUE, label="Color (neutral marker)")
    ax1.axvline(4.6, color="#888888", ls="--", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2)
    ax1.set_ylabel("Mean climb per 100k steps")
    ax1.set_ylim(-5, 58)
    ax1.set_title("(a) Biased vs. unbiased _remix climb", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper left")

    w1_h = fs["m4_biased_h"]["q2c-w1.0"]
    b_cats = ["Write-back\n(biased M4)", "Write-back\n(unbiased)", "Contact k=1\n(unbiased)"]
    xb = np.arange(len(b_cats))
    full_m = [w1_h["full"]["mean"], ua["q2c-w1.0"]["h_spd_full"]["mean"], ua["q3-k1.0"]["h_spd_full"]["mean"]]
    full_se = [w1_h["full"]["se"], ua["q2c-w1.0"]["h_spd_full"]["se"], ua["q3-k1.0"]["h_spd_full"]["se"]]
    bin_m = [w1_h["bin10k"]["mean"], ua["q2c-w1.0"]["h_spd_bin10k"]["mean"], ua["q3-k1.0"]["h_spd_bin10k"]["mean"]]
    bin_se = [w1_h["bin10k"]["se"], ua["q2c-w1.0"]["h_spd_bin10k"]["se"], ua["q3-k1.0"]["h_spd_bin10k"]["se"]]

    ax2.axhline(0, color="#aaaaaa", lw=0.8)
    ax2.bar(xb - w / 2, full_m, w, yerr=full_se, capsize=2, color=C_ORANGE, label="Pooled (full run)")
    ax2.bar(xb + w / 2, bin_m, w, yerr=bin_se, capsize=2, color=C_GREEN, label="Detrended (10k bins)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_cats, fontsize=7.6)
    ax2.set_ylabel("Parent–offspring slope (h)")
    ax2.set_ylim(-0.08, 0.85)
    ax2.set_title("(b) Temporal confounding vs. true h", loc="left", fontweight="bold")
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "fig4_remix_audit.pdf")
    plt.close(fig)


def fig5_two_simulators():
    """Fig 5: Fresh-seed confirmation across Tierra & Fixed Arena, plus clonal contact trajectories."""
    her = json.loads((RES / "tierra-heredity.json").read_text())
    fs = json.loads((RES / "figure-series.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 3.4), gridspec_kw={"width_ratios": [1.12, 1.10]})

    bars = her["bars"]
    y_pos = []
    cur = 0.0
    for i, b in enumerate(bars):
        if i > 0 and b["group"] != bars[i - 1]["group"]:
            cur += 0.7
        y_pos.append(cur)
        cur += 1.0
    y_pos = np.array(y_pos)

    ax1.axvline(0, color="#888888", lw=0.8)
    for y, b in zip(y_pos, bars):
        col = C_GREEN if b["group"] == "contact" else C_PURPLE
        ax1.errorbar(b["h_spd"]["mean"], y - 0.14, xerr=b["h_spd"]["se"], fmt="o", ms=4, color=col, capsize=2, lw=1.2)
        ax1.errorbar(b["h_col"]["mean"], y + 0.16, xerr=b["h_col"]["se"], fmt="s", ms=3.2, color=C_BLUE, capsize=1.8, lw=1.0, alpha=0.85)
    ax1.errorbar([], [], fmt="o", ms=4, color=C_PURPLE, label="Speed (write-back)")
    ax1.errorbar([], [], fmt="o", ms=4, color=C_GREEN, label="Speed (contact)")
    ax1.errorbar([], [], fmt="s", ms=3.2, color=C_BLUE, label="Neutral color")
    ax1.axhline(3.85, color="#cccccc", ls="--", lw=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([b["label"] for b in bars], fontsize=7.6)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.09, 0.52)
    ax1.set_xlabel("Within-window heritability h (± 1 SE)")
    ax1.set_title("(a) Two-simulator confirmation", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper right", fontsize=7.2)

    ct = fs["clone_trajectories"]
    t0_10 = np.arange(0, 11)
    sa_w0 = np.array(ct["w0"]["speed"], float)
    sa_w1 = np.array(ct["w1_unbiased"]["speed"], float)
    sa_ck = np.array(ct["contact_orig"]["speed"], float)
    ca_ck = np.array(ct["contact_orig"]["color_delta"], float)
    sa_rep = np.array(ct["contact_rep"]["speed"], float)

    ax2.axhline(60, color="#aaaaaa", lw=0.7, ls=":")
    for row in sa_ck:
        ax2.plot(t0_10, row, "-", color=C_GREEN, lw=0.7, alpha=0.28)
    ax2.plot(t0_10, np.nanmean(sa_ck, axis=0), "o-", ms=3.2, color=C_GREEN, lw=1.9, label="contact k=1 (8 runs + mean)")

    for row in sa_rep:
        ax2.plot(t0_10, row, "-", color=C_TEAL, lw=0.6, alpha=0.18)
    ax2.plot(t0_10, np.nanmean(sa_rep, axis=0), "s--", ms=2.8, color=C_TEAL, lw=1.6, label="contact k=1 replication (n=8)")

    ax2.plot(t0_10, np.nanmean(sa_w1, axis=0), "d--", ms=2.6, color=C_PURPLE, lw=1.3, label="write-back w=1 (unbiased)")
    ax2.plot(t0_10, np.nanmean(sa_w0, axis=0), ":", color=C_GRAY, lw=1.2, label="no transfer (w=0, k=0)")
    ax2.plot(t0_10, 60.0 + np.nanmean(ca_ck, axis=0), "^:", ms=2.4, color=C_BLUE, lw=1.1, label="contact k=1 neutral color")

    ax2.set_xlim(0, 10)
    ax2.set_ylim(44, 130)
    ax2.set_xticks([0, 2, 4, 6, 8, 10])
    ax2.set_xlabel("Tenth of 200k-step run")
    ax2.set_ylabel("Mean newborn speed (clone = 60)")
    ax2.set_title("(b) Clonal climb under contact transfer", loc="left", fontweight="bold")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left", fontsize=6.6, handlelength=1.5)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig5_two_simulators.pdf")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig1_mechanisms()
    fig2_sorting_plateau()
    fig3_why_plateau()
    fig4_remix_audit()
    fig5_two_simulators()
    for p in sorted(FIG_DIR.glob("*.pdf")):
        print(f"wrote {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
