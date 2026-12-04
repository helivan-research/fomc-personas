"""EXPERIMENT 14 (declared after inspecting index-by-decision scatters): combine the hawk-dove index
with the vote-share forecast.

Motivation: by realized decision (2022-26), the hawk-dove stance index separates hikes from holds best
(d' 2.25) while the forecast built on vote shares separates cuts best (d' 1.62); can the two be
combined to forecast both? Experiment 6 tested hawk-dove only as a HIKE channel on the earlier
snapshot (weight fit to zero); here it enters symmetrically, on the final snapshot.

Canonical machinery throughout (probability_index: hazard prior over decision history since 2006,
zero-lower-bound rule, walk-forward weight fitting on past meetings only).
  C0  vote-share anomalies only (canonical; weight lambda)
  C1  hawk-dove index only: walk-forward z-score z, f = [-z, 0, +z] (weight mu)
  C2  both channels, lambda and mu fit jointly
  C3  both channels, hawk-dove on the hike side only, f = [0, 0, +z] (experiment 6 re-run on this
      snapshot; added after C0-C2 were scored, because C2 helped hikes and hurt cuts)
Selection rule: full-record (2019-26) log-loss. Also reported: 2022-25, turns, P(realized) at hikes
and cuts.

Run:  python paper/experiments/combined_channels.py
"""
import itertools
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

BETA = ROOT / "paper" / ".cache" / "retrieval_cv" / "beta0.0_tau2.0_pit"
GRID = PI.LAMBDA_GRID


def fit_two(y, zlb, F1, F2, grid1, grid2, start):
    """Walk-forward joint fit of weights (w1, w2) on channels F1, F2 by log-likelihood on t < i."""
    st = PI.streaks(y)
    pri = [PI.hazard_prior(t, y, st) if t >= 1 else None for t in range(len(y))]

    def p_at(t, w1, w2):
        q = pri[t] * np.exp(w1 * F1[t] + w2 * F2[t])
        q = q / q.sum()
        return PI._zero_cut(q) if zlb[t] else q

    P = np.full((len(y), 3), np.nan)
    chosen = []
    combos = list(itertools.product(grid1, grid2))
    for i in range(start, len(y)):
        best, best_ll = combos[0], -1e18
        for w1, w2 in combos:
            ll = sum(np.log(p_at(t, w1, w2)[PI.CLS.index(y[t])] + 1e-12) for t in range(1, i))
            if ll > best_ll:
                best_ll, best = ll, (w1, w2)
        P[i] = p_at(i, *best)
        chosen.append(best)
    return P, chosen


def main():
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = PI.build()
    dates, y_cur = b["dates"], b["y"]
    u = fp.axis(fp.load_anchors())
    xu = np.array([float(fp.embed([r for rs in json.loads((BETA / f"resp_{d}.json").read_text()).values()
                                   for r in rs if r]).mean(0) @ u) for d in dates])
    z = PI.zwf(xu)
    F_vote = np.stack([b["sca"], np.zeros(len(dates)), b["sha"]], axis=1)
    F_hd = np.stack([-z, np.zeros(len(dates)), z], axis=1)
    F_hd_hike = np.stack([np.zeros(len(dates)), np.zeros(len(dates)), z], axis=1)

    y, zlb, off = PI.history_context(y_cur, b["zlb"])
    pad = lambda F: np.concatenate([np.zeros((off, 3)), F])
    start = off + PI.START
    variants = {
        "C0 votes only (canonical)": fit_two(y, zlb, pad(F_vote), pad(F_hd), GRID, (0.0,), start),
        "C1 hawk-dove only":         fit_two(y, zlb, pad(F_vote), pad(F_hd), (0.0,), GRID, start),
        "C2 votes + hawk-dove":      fit_two(y, zlb, pad(F_vote), pad(F_hd), GRID, GRID, start),
        "C3 votes + hawk-dove hike": fit_two(y, zlb, pad(F_vote), pad(F_hd_hike), GRID, GRID, start),
    }
    full = np.array([d >= "2019" for d in dates])
    m22 = np.array(["2022" <= d < "2026" for d in dates])
    turns = np.array([d in ("2022-03-16", "2024-09-18", "2025-09-17", "2026-09-16") for d in dates])
    print(f"{'variant':<28} {'LL full':>8} {'RPS full':>8} {'LL 22-25':>8} {'RPS@turn':>8} "
          f"{'med P(hike)|hike':>16} {'med P(cut)|cut':>14}  last (lambda, mu)")
    for name, (P_all, ch) in variants.items():
        P = P_all[off:]
        ok = ~np.isnan(P[:, 0])
        ph = np.nanmedian(P[ok & full & (y_cur == 1), 2])
        pc = np.nanmedian(P[ok & full & (y_cur == -1), 0])
        print(f"{name:<28} {PI.logloss(P, y_cur, full):>8.3f} {PI.rps(P, y_cur, full):>8.3f} "
              f"{PI.logloss(P, y_cur, m22):>8.3f} {PI.rps(P, y_cur, turns):>8.3f} {ph:>16.2f} {pc:>14.2f}  {ch[-1]}")
        for t in ("2022-03-16", "2024-09-18", "2025-09-17", "2026-09-16"):
            i = dates.index(t)
            print(f"      {t} {b['dec'][t]['label']:<4} P(realized) {P[i, PI.CLS.index(y_cur[i])]:.2f}")


if __name__ == "__main__":
    main()
