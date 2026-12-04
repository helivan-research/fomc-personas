"""Figure: the persona-based index and the published forecast (paper Section 6).

  (a) the hawk-dove index (committee mean projection of the 15 stance questions, beta=0; the site's
      chart) against the federal funds target ceiling, 2018-2026
  (b) the published forecast (paper/experiments/final_forecast.py): P(cut) / P(hold) / P(hike) for each
      meeting, made before it with information available then, with the realized decision marked
  (c) the lead: Kendall's tau between the hawk-dove index at t and the target level at t+s

Run:  python paper/fig_forecast.py          (writes paper/figures/fig_forecast.pdf)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "paper", ROOT / "paper" / "experiments"):
    sys.path.insert(0, str(p))

import fomc_personas as fp                 # noqa: E402
from fomc_personas import macro            # noqa: E402
import probability_index as PI            # noqa: E402
import final_forecast as FF                # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
BETA0 = ROOT / "paper" / ".cache" / "retrieval_cv" / "beta0.0_tau2.0_pit"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3})
RED, BLUE, GREY = "#C44E52", "#4C72B0", "#8a8f98"
SHIFTS = range(-2, 13)


def main():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = FF.build()
    dates, y, P = b["dates"], b["y"], b["P"]
    series = macro.load_fred()
    L = np.array([macro.macro_briefing(series, d)[0]["target_upper"] for d in dates], float)
    u = fp.axis(fp.load_anchors())
    idx = np.array([FF.committee_projection(BETA0 / f"resp_{d}.json", u) for d in dates])
    t = pd.to_datetime(dates)

    fig = plt.figure(figsize=(7.0, 2.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 0.8], wspace=0.62)

    ax = fig.add_subplot(gs[0])
    ax.plot(t, idx, color=RED, lw=1.2, marker="o", ms=2)
    ax.set_ylabel("hawk--dove index", color=RED)
    ax.tick_params(axis="y", colors=RED)
    ax2 = ax.twinx()
    ax2.step(t, L, where="post", color="k", lw=1.0)
    ax2.set_ylabel("target ceiling (%)")
    ax2.grid(False)
    ax.set_title("(a) index and the target rate", fontsize=8)

    ax = fig.add_subplot(gs[1])
    ok = ~np.isnan(P[:, 0])
    tt, pp = t[ok], P[ok]
    ax.stackplot(tt, pp[:, 0], pp[:, 1], pp[:, 2], colors=[BLUE, "#c9ccd3", RED], step="mid",
                 labels=["cut", "hold", "hike"], alpha=0.9)
    yy = y[ok]
    for cls, col, lev in ((-1, BLUE, 0.04), (1, RED, 0.96)):
        m = yy == cls
        ax.scatter(tt[m], np.full(m.sum(), lev), marker="v" if cls == -1 else "^", s=9, color="k", zorder=3)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=6.5, frameon=False,
              handlelength=1.0, columnspacing=1.0)
    ax.set_title("(b) forecast probabilities", fontsize=8)
    ax.grid(False)

    ax = fig.add_subplot(gs[2])
    win = np.array([d < "2026" for d in dates])           # the paper window, as lead_stats.py
    xi, Li = idx[win], L[win]
    taus = []
    for s in SHIFTS:
        if s >= 0:
            a, c = xi[:len(xi) - s], Li[s:]
        else:
            a, c = xi[-s:], Li[:len(Li) + s]
        taus.append(kendalltau(a, c).correlation)
    ax.plot(list(SHIFTS), taus, color=RED, marker="o", ms=2.5, lw=1.2)
    ax.axvline(0, color=GREY, lw=0.8, ls="--")
    k = int(np.argmax(taus))
    ax.text(0.97, 0.06, f"peak $\\tau={taus[k]:.2f}$\nat $s={list(SHIFTS)[k]:+d}$", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7)
    ax.set_xlabel("index leads rate by $s$ meetings")
    ax.set_ylabel("Kendall's $\\tau$")
    ax.set_title("(c) lead", fontsize=8)

    for a in fig.axes[:3]:
        if a.get_xlabel() == "":
            a.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
            a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "fig_forecast.pdf", bbox_inches="tight")
    print(f"wrote {FIG / 'fig_forecast.pdf'}  (peak lead tau {taus[k]:.2f} at {list(SHIFTS)[k]:+d})")


if __name__ == "__main__":
    main()
