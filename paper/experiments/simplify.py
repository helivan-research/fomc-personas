"""EXPERIMENT 24 (ladder declared before scoring; point-in-time caches): can the forecast drop its tuning
knobs without losing accuracy? Go from the canonical forecast to a lean one, one fixed simplification per
step. No step is selected on results; every row is reported.

  S0  canonical: 5 mirrored cut/hike pairs, two-way parse; new members start at fixed defaults
      (0.5 hike / 0.15 cut until 3 meetings); hazard prior by (previous decision, run-length bucket);
      lambda from the menu probability_index.LAMBDA_GRID, re-fit walk-forward
  S1  + lambda fit exactly (maximum likelihood on all earlier meetings, equal weight) -- no menu
  S2  + members omitted until they have 3 earlier meetings -- no new-member defaults
  S3  + hazard prior by previous decision only -- no run-length buckets
  S4  + the 25 neutral questions of experiment 22, each answer read once as cut / hold / hike (support
        cut -> cut, support hike -> hike, opposes both -> hold; unclear skipped) -- the LEAN model
Diagnostics (not results): S4 with the 50-item pool (25 pairs + 25 neutral); S4 with run-length buckets.
Note the neutral questions were chosen after experiment 22 scored them, so S4 is confirmed only by
meetings after 2026-12-03.

Run:  python paper/experiments/simplify.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent.parent.parent
for p in (ROOT, ROOT / "paper", ROOT / "paper" / "experiments"):
    sys.path.insert(0, str(p))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from fomc_personas import macro            # noqa: E402
import probability_index as PI            # noqa: E402
import question_pool as Q                  # noqa: E402
import timing_projection as TP             # noqa: E402

LAM_MAX = 64.0


def forecast_exact(y_cur, fmat_cur, zlb_cur, buckets=True, start=PI.START):
    """Canonical hazard x tilt forecast with lambda fit exactly (bounded 1-D maximum likelihood)."""
    y, zlb, off = PI.history_context(y_cur, zlb_cur)
    F = np.concatenate([np.zeros((off, 3)), np.asarray(fmat_cur, float)])
    streak = PI.streaks(y) if buckets else np.ones(len(y), int)
    pri = [PI.hazard_prior(t, y, streak) if t >= 1 else None for t in range(len(y))]
    idx = [PI.CLS.index(v) for v in y]

    def p_at(t, lam):
        q = PI.tilt(pri[t], lam, F[t])
        return PI._zero_cut(q) if zlb[t] else q

    P, lams = np.full((len(y), 3), np.nan), []
    for i in range(off + start, len(y)):
        ts = [t for t in range(1, i) if np.any(F[t] != 0)]        # meetings where lambda matters
        nll = lambda lam: -sum(np.log(p_at(t, lam)[idx[t]] + 1e-12) for t in ts)
        lam = minimize_scalar(nll, bounds=(0.0, LAM_MAX), method="bounded").x if ts else 0.0
        lams.append(lam)
        P[i] = p_at(i, lam)
    return P[off:], lams


def anomalies(sup, dates, defaults=True):
    """Member-debiased committee anomalies; defaults=False omits members with < MIN_HIST meetings."""
    if defaults:
        return PI.anomaly_series(sup, dates)
    hist, sha, sca = {}, [], []
    for d in dates:
        hs, cs = [], []
        for m, (sh, sc) in sup[d].items():
            ph, pc = hist.get(m, ([], []))
            if not np.isnan(sh) and len(ph) >= PI.MIN_HIST:
                hs.append(sh - np.mean(ph))
            if not np.isnan(sc) and len(pc) >= PI.MIN_HIST:
                cs.append(sc - np.mean(pc))
        sha.append(np.mean(hs) if hs else 0.0)
        sca.append(np.mean(cs) if cs else 0.0)
        for m, (sh, sc) in sup[d].items():
            h = hist.setdefault(m, ([], []))
            if not np.isnan(sh):
                h[0].append(sh)
            if not np.isnan(sc):
                h[1].append(sc)
    return np.array(sha), np.array(sca)


def neutral_support(dates):
    """{date: {member: (hike share, cut share)}} from the 25 neutral questions, one 3-way reading each."""
    sup = {}
    for d in dates:
        h = json.loads((Q.POOL / "parse" / f"neutral_hike_{d}.json").read_text())
        c = json.loads((Q.POOL / "parse" / f"neutral_cut_{d}.json").read_text())
        sup[d] = {}
        for m in set(h) | set(c):
            labels = []
            for q in range(len(Q.NEUTRAL)):
                vh, vc = h.get(m, {}).get(str(q), "unclear"), c.get(m, {}).get(str(q), "unclear")
                if vh == "support" and vc != "support":
                    labels.append(1)
                elif vc == "support" and vh != "support":
                    labels.append(-1)
                elif vh == "oppose" and vc == "oppose":
                    labels.append(0)
            if labels:
                labels = np.array(labels)
                sup[d][m] = (float(np.mean(labels == 1)), float(np.mean(labels == -1)))
    return sup


def main():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = PI.build()
    dates, y, zlb = b["dates"], b["y"], b["zlb"]
    zero = np.zeros(len(dates))
    full = np.array([d >= "2019" for d in dates])
    pre = full & np.array([d < PI.CUTOFF for d in dates])
    post = np.array([d >= PI.CUTOFF for d in dates])
    turns = np.array([d in TP.TURNS for d in dates])
    win = np.array([d >= "2022" for d in dates])
    chg = np.concatenate([[False], y[1:] != y[:-1]])

    def acc(P, m):
        ok = m & ~np.isnan(P[:, 0])
        pred = np.array(PI.CLS)[np.argmax(np.nan_to_num(P, nan=-1), 1)]
        return f"{int((pred[ok] == y[ok]).sum())}/{int(ok.sum())}"

    report = {}

    def row(name, P, lams):
        r = {"ll": PI.logloss(P, y, full), "rps": PI.rps(P, y, full), "ll_pre": PI.logloss(P, y, pre),
             "ll_post": PI.logloss(P, y, post), "rps_turns": PI.rps(P, y, turns), "acc22": acc(P, win),
             "acc_chg": acc(P, win & chg), "lambda_last": float(lams[-1])}
        report[name] = r
        print(f"{name:<44} {r['ll']:>7.3f} {r['rps']:>6.3f} {r['ll_pre']:>7.3f} {r['ll_post']:>7.3f} "
              f"{r['rps_turns']:>6.3f} {r['acc22']:>6} {r['acc_chg']:>5}  lam={lams[-1]:.2f}   "
              + " ".join(f"{P[dates.index(t), PI.CLS.index(y[dates.index(t)])]:.2f}" for t in TP.TURNS))

    fm = lambda sha, sca: np.stack([sca, zero, sha], 1)
    sup_pairs, _ = PI.load_support()
    sup_neut = neutral_support(dates)
    print(f"{'':<44} {'LL full':>7} {'RPS':>6} {'LL pre':>7} {'LL post':>7} {'turns':>6} {'acc22+':>6} "
          f"{'@chg':>5}             P(realized) at turns 22-03 24-09 25-09 26-09")
    P, lams = PI.with_history(y, fm(b["sha"], b["sca"]), zlb)
    row("S0 canonical", P, lams)
    row("S1 + exact lambda", *forecast_exact(y, fm(*anomalies(sup_pairs, dates)), zlb))
    row("S2 + omit new members", *forecast_exact(y, fm(*anomalies(sup_pairs, dates, False)), zlb))
    row("S3 + prior by previous decision only",
        *forecast_exact(y, fm(*anomalies(sup_pairs, dates, False)), zlb, buckets=False))
    lean = fm(*anomalies(sup_neut, dates, False))
    row("S4 + 25 neutral q, 3-way reading (LEAN)", *forecast_exact(y, lean, zlb, buckets=False))
    print("--- diagnostics ---")
    row("  LEAN with run-length buckets", *forecast_exact(y, lean, zlb, buckets=True))
    items = Q.load_vote_items(dates)
    pool = [f"ORIG{i}" for i in range(5)] + [f"NEW{i}" for i in range(20)] + [f"NEUT{i}" for i in range(25)]
    row("  LEAN settings, 50-item pool (two-way parse)",
        *forecast_exact(y, fm(*anomalies(Q.support(items, pool, dates), dates, False)), zlb, buckets=False))
    (PI.HIST / "exp24_simplify.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
