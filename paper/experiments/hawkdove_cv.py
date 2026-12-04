"""EXPERIMENT 26 (family and selection rules declared before scoring; point-in-time caches): a hawk-dove
forecast whose settings are chosen by LEAK-FREE nested walk-forward validation.

Every candidate reads persona answers through the fixed hawk-dove anchor axis (committee mean of each
member's mean projection), walk-forward z-scored, f = [-z, 0, z], into the lean forecast (run-length
hazard prior over decision history since 2006, zero-lower-bound rule, lambda fit exactly on earlier
meetings). Candidates = answer set x baseline:
  answer sets  STANCE50  the 15 canonical + 35 new stance questions (beta=0 retrieval)
               TIMING10  the 5 canonical cut + 5 hike questions (beta=0.6)
               PAIRS50   all 25 cut/hike pairs of experiment 22 (both sides)
               NEUT25    the 25 neutral rate questions
               RATE75    PAIRS50 + NEUT25
  baselines    raw | member (minus own trailing mean) | gap (residual of a walk-forward OLS on the rate
               level) | member+gap
RESULTS (each uses, at meeting t, only forecasts and outcomes of meetings before t):
  WF-BEST   the candidate with the lowest summed log-loss on its earlier forecasts
  WF-BMA    all candidates averaged with weights proportional to exp(-summed earlier log-loss)
            (Bayesian model averaging under equal prior weights; no extra setting)
No leave-one-out selection: it chooses with later meetings. Single-candidate rows are diagnostics.

Run:  python paper/experiments/hawkdove_cv.py
"""
import json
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
import vote_battery as V                   # noqa: E402
import simplify as S                       # noqa: E402

OUT = PI.HIST / "exp26_hawkdove_cv.json"
# answers at retrieval recency weight persona.BETA (1.5); the original run used 0 (stance) and 0.6
SETS = {
    "STANCE50": [Q.BETA0, Q.POOL / f"stance_new_b{Q.B}"],
    "TIMING10": [V.CUT_CACHE, V.HIKE_CACHE],
    "PAIRS50": [V.CUT_CACHE, V.HIKE_CACHE, Q.POOL / f"cut_new_b{Q.B}", Q.POOL / f"hike_new_b{Q.B}"],
    "NEUT25": [Q.POOL / f"neutral_b{Q.B}"],
}
SETS["RATE75"] = SETS["PAIRS50"] + SETS["NEUT25"]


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
    idx = np.array([PI.CLS.index(v) for v in y])

    def acc(P, m):
        ok = m & ~np.isnan(P[:, 0])
        pred = np.array(PI.CLS)[np.argmax(np.nan_to_num(P, nan=-1), 1)]
        return f"{int((pred[ok] == y[ok]).sum())}/{int(ok.sum())}"

    report = {}

    def row(name, P):
        r = {"ll": PI.logloss(P, y, full), "rps": PI.rps(P, y, full), "ll_pre": PI.logloss(P, y, pre),
             "rps_pre": PI.rps(P, y, pre), "ll_post": PI.logloss(P, y, post), "rps_post": PI.rps(P, y, post),
             "acc22": acc(P, win), "acc_chg": acc(P, win & chg)}
        report[name] = r
        print(f"{name:<28} {r['ll']:>7.3f} {r['rps']:>6.3f} {r['ll_pre']:>7.3f} {r['rps_pre']:>7.3f} "
              f"{r['ll_post']:>7.3f} {r['rps_post']:>8.3f} {r['acc22']:>6} {r['acc_chg']:>5}", flush=True)

    print(f"{'':<28} {'LL full':>7} {'RPS':>6} {'LL pre':>7} {'RPS pre':>7} {'LL post':>7} {'RPS post':>8} "
          f"{'acc22+':>6} {'@chg':>5}")
    row("reference: current forecast", b["P"])
    sym = lambda x: np.stack([-PI.zwf(x), zero, PI.zwf(x)], 1)
    menu = {}
    for sname, dirs in SETS.items():
        proj = D.projections(dates, u, dirs)
        x_raw, x_mem = D.raw(proj, dates), TP.debiased(proj, dates)
        for tag, x in (("raw", x_raw), ("member", x_mem), ("gap", H.gap(x_raw, L)),
                       ("member+gap", H.gap(x_mem, L))):
            name = f"{sname} {tag}"
            menu[name] = S.forecast_exact(y, sym(x), zlb)[0]
            row(f"  {name}", menu[name])

    names = list(menu)
    ok = ~np.isnan(menu[names[0]][:, 0])
    ll = np.array([np.where(ok, -np.log(menu[n][np.arange(len(idx)), idx] + 1e-12), 0.0) for n in names])
    cum = np.cumsum(ll, axis=1)
    best, bma, picks = np.full((len(idx), 3), np.nan), np.full((len(idx), 3), np.nan), []
    for t in np.where(ok)[0]:
        past = cum[:, t - 1]                         # summed log-loss on forecasts before t
        k = int(np.argmin(past))
        best[t] = menu[names[k]][t]
        picks.append(names[k])
        w = np.exp(-(past - past.min()))
        w /= w.sum()
        bma[t] = sum(w[j] * menu[n][t] for j, n in enumerate(names))
    print("--- leak-free nested walk-forward ---")
    row("WF-BEST", best)
    print("      picks: " + ", ".join(f"{n} x{picks.count(n)}"
                                      for n in sorted(set(picks), key=picks.count, reverse=True)))
    row("WF-BMA", bma)
    report["picks"] = picks
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
