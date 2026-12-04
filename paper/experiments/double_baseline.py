"""EXPERIMENT 20 (design declared before scoring; point-in-time caches): hawk-dove projections against
BOTH baselines -- each member's own trailing mean (experiment 19) AND the level the current rate
implies (experiment 16's gap: residual of an OLS fit x ~ L on meetings before t).

Family (2 signals x 4 baselines), each walk-forward z-scored, f = [-z, 0, z], single lambda re-fit
walk-forward with the canonical hazard prior / zero-lower-bound rule:
  S1 = 15 stance questions (beta=0); S2 = the ten timing answers
  raw | member (minus own trailing mean) | gap (to rate) | member+gap (member-debiased, then gap)
RESULTS: hindsight-free selection over the eight (WF: lowest past log-loss; LOO: lowest log-loss on
all other forecast meetings). Single rows are diagnostics; the canonical vote forecast is a reference.

Run:  python paper/experiments/double_baseline.py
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


def main():
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = PI.build()
    dates, y = b["dates"], b["y"]
    series = macro.load_fred()
    L = np.array([macro.macro_briefing(series, d)[0]["target_upper"] for d in dates], float)
    u = fp.axis(fp.load_anchors())

    full = np.array([d >= "2019" for d in dates])
    m22 = np.array(["2022" <= d < "2026" for d in dates])
    m26 = np.array([d >= "2026" for d in dates])
    post = np.array([d >= "2024" for d in dates])
    turns = np.array([d in TP.TURNS for d in dates])
    win = np.array([d >= "2022" for d in dates])
    chg = np.concatenate([[False], y[1:] != y[:-1]])

    def acc(P, m):
        ok = m & ~np.isnan(P[:, 0])
        pred = np.array(PI.CLS)[np.argmax(np.nan_to_num(P, nan=-1), 1)]
        return f"{int((pred[ok] == y[ok]).sum())}/{int(ok.sum())}"

    def row(name, P):
        print(f"{name:<22} {PI.logloss(P, y, full):>7.3f} {PI.rps(P, y, full):>6.3f} "
              f"{PI.logloss(P, y, m22):>7.3f} {PI.logloss(P, y, m26):>6.3f} {PI.rps(P, y, turns):>6.3f} "
              f"{PI.rps(P, y, post):>6.3f} {acc(P, win):>6} {acc(P, win & chg):>5}   "
              + " ".join(f"{P[dates.index(t), PI.CLS.index(y[dates.index(t)])]:.2f}" for t in TP.TURNS))

    zero = np.zeros(len(dates))
    sym = lambda x: np.stack([-PI.zwf(x), zero, PI.zwf(x)], 1)
    print(f"{'':<22} {'LL full':>7} {'RPS':>6} {'LL22-25':>7} {'LL26':>6} {'turns':>6} {'post':>6} "
          f"{'acc22+':>6} {'@chg':>5}   P(realized) at turns 22-03 24-09 25-09 26-09")
    row("votes (canonical)", b["P"])

    menu = {}
    for sig, dirs in (("S1", [D.BETA0]), ("S2", list(D.DIRS.values()))):
        proj = D.projections(dates, u, dirs)
        x_raw, x_mem = D.raw(proj, dates), TP.debiased(proj, dates)
        for tag, x in (("raw", x_raw), ("member", x_mem), ("gap", H.gap(x_raw, L)),
                       ("member+gap", H.gap(x_mem, L))):
            P, _ = PI.with_history(y, sym(x), b["zlb"])
            menu[f"{sig} {tag}"] = P
            row(f"{sig} {tag}", P)

    print("--- hindsight-free selection over the eight hawk-dove variants ---")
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
        row(f"{sel} selection", Pm)
        print("      picks: " + ", ".join(f"{n} x{picks.count(n)}"
                                          for n in sorted(set(picks), key=picks.count, reverse=True)))


if __name__ == "__main__":
    main()
