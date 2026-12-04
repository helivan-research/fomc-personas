"""EXPERIMENT 25 (diagnostic family; point-in-time caches): the 25 neutral rate questions of experiment
22 read through the hawk-dove axis instead of parsed into cut / hold / hike.

Signal: each member's mean projection of their neutral answers onto the fixed anchor axis; committee mean.
Baselines (as experiment 20): raw | member (minus own trailing mean; members with < MIN_HIST meetings
omitted) | gap (residual of a walk-forward OLS on the rate level) | member+gap. Walk-forward z-scored,
f = [-z, 0, z]; lean-model forecast (run-length hazard prior, lambda fit exactly). The parsed reading
(experiment 24 lean model) is the reference. Hindsight-free WF / LOO selection over the four baselines.

Run:  python paper/experiments/neutral_projection.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
for p in (ROOT, ROOT / "paper", ROOT / "paper" / "experiments"):
    sys.path.insert(0, str(p))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import fomc_personas as fp                 # noqa: E402
from fomc_personas import macro            # noqa: E402
import probability_index as PI            # noqa: E402
import timing_projection as TP             # noqa: E402
import hawkdove_forecast as H              # noqa: E402
import debias_ablation as D                # noqa: E402
import question_pool as Q                  # noqa: E402
import simplify as S                       # noqa: E402


def main():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = PI.build()
    dates, y, zlb = b["dates"], b["y"], b["zlb"]
    series = macro.load_fred()
    L = np.array([macro.macro_briefing(series, d)[0]["target_upper"] for d in dates], float)
    u = fp.axis(fp.load_anchors())
    zero = np.zeros(len(dates))
    full = np.array([d >= "2019" for d in dates])
    pre = full & np.array([d < PI.CUTOFF for d in dates])
    post = np.array([d >= PI.CUTOFF for d in dates])
    win = np.array([d >= "2022" for d in dates])
    chg = np.concatenate([[False], y[1:] != y[:-1]])

    def acc(P, m):
        ok = m & ~np.isnan(P[:, 0])
        pred = np.array(PI.CLS)[np.argmax(np.nan_to_num(P, nan=-1), 1)]
        return f"{int((pred[ok] == y[ok]).sum())}/{int(ok.sum())}"

    def row(name, P):
        print(f"{name:<40} {PI.logloss(P, y, full):>7.3f} {PI.rps(P, y, full):>6.3f} "
              f"{PI.logloss(P, y, pre):>7.3f} {PI.logloss(P, y, post):>7.3f} {acc(P, win):>6} "
              f"{acc(P, win & chg):>5}   "
              + " ".join(f"{P[dates.index(t), PI.CLS.index(y[dates.index(t)])]:.2f}" for t in TP.TURNS))

    print(f"{'':<40} {'LL full':>7} {'RPS':>6} {'LL pre':>7} {'LL post':>7} {'acc22+':>6} {'@chg':>5}   "
          f"P(realized) at turns 22-03 24-09 25-09 26-09")
    lean = np.stack([*S.anomalies(S.neutral_support(dates), dates, False)[::-1]], 1)
    row("reference: parsed 3-way (lean model)",
        S.forecast_exact(y, np.stack([lean[:, 0], zero, lean[:, 1]], 1), zlb)[0])

    proj = D.projections(dates, u, [Q.POOL / "neutral"])
    x_raw, x_mem = D.raw(proj, dates), TP.debiased(proj, dates)
    sym = lambda x: np.stack([-PI.zwf(x), zero, PI.zwf(x)], 1)
    menu = {}
    for tag, x in (("raw", x_raw), ("member", x_mem), ("gap", H.gap(x_raw, L)),
                   ("member+gap", H.gap(x_mem, L))):
        menu[tag] = S.forecast_exact(y, sym(x), zlb)[0]
        row(f"projected: {tag}", menu[tag])

    names = list(menu)
    idx = np.array([PI.CLS.index(v) for v in y])
    ok = ~np.isnan(menu[names[0]][:, 0])
    ll = np.array([np.where(ok, -np.log(menu[n][np.arange(len(idx)), idx] + 1e-12), 0.0) for n in names])
    tot, cum = ll.sum(1), np.cumsum(ll, axis=1)
    for sel in ("WF", "LOO"):
        Pm, picks = np.full((len(idx), 3), np.nan), []
        for t in np.where(ok)[0]:
            k = int(np.argmin(cum[:, t - 1] if sel == "WF" else tot - ll[:, t]))
            Pm[t] = menu[names[k]][t]
            picks.append(names[k])
        row(f"{sel} selection over the four", Pm)
        print("      picks: " + ", ".join(f"{n} x{picks.count(n)}"
                                          for n in sorted(set(picks), key=picks.count, reverse=True)))


if __name__ == "__main__":
    main()
