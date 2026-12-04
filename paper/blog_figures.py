"""Figures for the Wavelength Perspectives post ("Using AI to Model FOMC Decisions"), from the committed
pipeline only (dataset revision in .cache/DATASET_REVISION).

  blog_fig2.png  Hawk-dove persona index (committee mean projection, 15 stance questions, point-in-time
                 corpus + as-of briefing) above the fed funds target, 2018 - latest decided meeting.
                 Two stacked panels sharing the time axis (no dual y-axis).
  blog_fig3.png  Share of walk-forward meetings, 2022 - latest, where each forecast's most likely
                 outcome was the realized decision (forecasts from proper_scoring_table.models()).

Run:  python paper/blog_figures.py  [out_dir]     (needs the cached generations; no API calls)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "paper", ROOT / "paper" / "experiments"):
    sys.path.insert(0, str(p))

import fomc_personas as fp                       # noqa: E402
import proper_scoring_table as T                 # noqa: E402
import probability_index as PI                   # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper" / "figures"
BETA0 = ROOT / "paper" / ".cache" / "retrieval_cv" / "beta0.0_tau2.0_pit"
INK, MUTED, GRID = "#1f2328", "#6e7781", "#e6e8eb"
OURS, OTHER = "#2563eb", "#c4c8cc"
HIKE, CUT = "#c2410c", "#2563eb"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def fig2(dates, y, series):
    u = fp.axis(fp.load_anchors())
    idx = np.array([float(fp.embed([r for rs in json.loads((BETA0 / f"resp_{d}.json").read_text()).values()
                                    for r in rs if r]).mean(0) @ u) for d in dates])
    t = pd.to_datetime(dates)
    tgt = pd.Series(series["target"]); tgt.index = pd.to_datetime(tgt.index)
    tgt = tgt[(tgt.index >= t[0] - pd.Timedelta(days=60)) & (tgt.index <= t[-1] + pd.Timedelta(days=30))]

    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True, height_ratios=[1.15, 1])
    for ax in (a, b):
        for ti, yi in zip(t, y):
            if yi:
                ax.axvspan(ti - pd.Timedelta(days=9), ti + pd.Timedelta(days=9),
                           color=HIKE if yi > 0 else CUT, alpha=0.12, lw=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    a.plot(t, idx, color=OURS, lw=2, marker="o", ms=3.5)
    a.set_ylabel("Persona index\n(more hawkish ↑)")
    a.set_title("Persona-based index (top) and fed funds target (bottom), "
                f"{t[0].year}–{t[-1].strftime('%b %Y')}", loc="left", fontsize=10.5, color=INK)
    b.step(tgt.index, tgt.values, where="post", color=INK, lw=2)
    b.set_ylabel("Target, upper bound (%)")
    b.set_xlim(t[0] - pd.Timedelta(days=60), t[-1] + pd.Timedelta(days=45))
    b.text(0.01, 0.92, "shading: meetings with a hike (orange) or cut (blue)",
           transform=b.transAxes, fontsize=8.5, color=MUTED, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "blog_fig2.png", dpi=200)
    plt.close(fig)


def fig3(dates, y, M):
    d = np.array(dates)
    win = d >= "2022"
    chg = np.concatenate([[False], y[1:] != y[:-1]])

    def acc(P, m):
        ok = m & ~np.isnan(P[:, 0])
        pred = np.array(PI.CLS)[np.argmax(np.nan_to_num(P, nan=-1), 1)]
        return int((pred[ok] == y[ok]).sum()), int(ok.sum())

    rows = [("Persona forecast (ours)", "PBI-vote (ours)"),
            ("Repeat last decision", "persistence (hedged)"),
            ("Personas vote directly", "direct-vote (ablation)"),
            ("Decision history alone", "hazard prior only"),
            ("Macro model, same data", "macro logit"),
            ("Personas without the briefing", "static hazard+tilt"),
            ("Hawk–dove index", "hawk-dove hazard+tilt"),
            ("Scoring retrieved text", "retrieved hazard+tilt"),
            ("Taylor rule", "Taylor logit")]
    vals = [(lab, *acc(M[k], win), *acc(M[k], win & chg)) for lab, k in rows]
    vals = [vals[0]] + sorted(vals[1:], key=lambda v: -v[1])
    hold = int(((y == 0) & win & ~np.isnan(M["PBI-vote (ours)"][:, 0])).sum())

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ys = np.arange(len(vals))[::-1]
    for yy, (lab, k, n, kc, nc) in zip(ys, vals):
        ours = lab.startswith("Persona forecast")
        ax.barh(yy, k / n, height=0.62, color=OURS if ours else OTHER)
        ax.text(k / n + 0.01, yy, f"{k / n:.0%}", va="center", fontsize=9.5, color=INK,
                fontweight="bold" if ours else "normal")
        ax.text(-0.01, yy, lab, ha="right", va="center", fontsize=9.5, color=INK,
                fontweight="bold" if ours else "normal")
        ax.text(-0.01, yy - 0.36, f"{kc} of {nc} at decision changes", ha="right", va="center",
                fontsize=7.5, color=MUTED)
    ax.axvline(hold / n, color=MUTED, ls=":", lw=1)
    ax.text(hold / n, -0.95, f"{hold / n:.0%}: always predict hold", ha="center", fontsize=8, color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.2, len(vals) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    fig.suptitle(f"Share of {n} walk-forward meetings ({dates[np.argmax(win)][:4]}–"
                 f"{pd.Timestamp(dates[-1]).strftime('%b %Y')}) where the forecast's\nmost likely "
                 "outcome was the realized decision", x=0.02, ha="left", fontsize=10, color=INK)
    fig.subplots_adjust(left=0.36, right=0.97, top=0.86, bottom=0.04)
    fig.savefig(OUT / "blog_fig3.png", dpi=200)
    plt.close(fig)
    for v in vals:
        print(f"  {v[0]:<30} {v[1]}/{v[2]} = {v[1] / v[2]:.2f}   at changes {v[3]}/{v[4]}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dates, y, M = T.models()
    fig2(dates, y, fp.macro.load_fred())
    fig3(dates, y, M)
    print(f"wrote {OUT / 'blog_fig2.png'}, {OUT / 'blog_fig3.png'}  (through {dates[-1]})")


if __name__ == "__main__":
    main()
