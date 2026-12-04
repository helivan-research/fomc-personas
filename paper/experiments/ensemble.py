"""EXPERIMENT 27 (combinations declared before scoring; point-in-time caches): do the two reported
forecasts ensemble?
  VOTE  lean vote reading: 25 neutral questions, 3-way reading, member-debiased (new members omitted)
  HD    hawk-dove: all 75 rate answers (25 pairs both sides + 25 neutral) projected on the anchor axis,
        gap to the rate, walk-forward z-scored, f = [-z, 0, z]
Both: run-length hazard prior since 2006, zero-lower-bound rule. Combinations, all leak-free:
  E1  equal-weight average of the two forecasts' probabilities (no fitted weight)
  E2  joint tilt P ~ prior * exp(l1 f_VOTE + l2 f_HD), (l1, l2) fit exactly by maximum likelihood on
      earlier meetings
  E3  walk-forward Bayesian model averaging of VOTE and HD (weights ~ exp(-earlier summed log-loss))
  E4  walk-forward log-loss-optimal mixing weight w in [0, 1] on earlier meetings
Run:  python paper/experiments/ensemble.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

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
import hawkdove_forecast as H              # noqa: E402
import debias_ablation as D                # noqa: E402
import simplify as S                       # noqa: E402
import hawkdove_cv as CV                   # noqa: E402

LAM_MAX = 64.0


def forecast_joint(y_cur, fmats, zlb_cur, start=PI.START):
    """Run-length hazard prior x exp(sum_k l_k f_k), (l_k) fit exactly on earlier meetings."""
    y, zlb, off = PI.history_context(y_cur, zlb_cur)
    Fs = [np.concatenate([np.zeros((off, 3)), np.asarray(f, float)]) for f in fmats]
    streak = PI.streaks(y)
    pri = [PI.hazard_prior(t, y, streak) if t >= 1 else None for t in range(len(y))]
    idx = [PI.CLS.index(v) for v in y]

    def p_at(t, lams):
        q = pri[t] * np.exp(sum(l * F[t] for l, F in zip(lams, Fs)))
        q = q / q.sum()
        return PI._zero_cut(q) if zlb[t] else q

    P, x0 = np.full((len(y), 3), np.nan), np.ones(len(Fs))
    for i in range(off + start, len(y)):
        ts = [t for t in range(1, i) if any(np.any(F[t] != 0) for F in Fs)]
        nll = lambda l: -sum(np.log(p_at(t, l)[idx[t]] + 1e-12) for t in ts)
        x0 = minimize(nll, x0, bounds=[(0.0, LAM_MAX)] * len(Fs), method="L-BFGS-B").x if ts else x0
        P[i] = p_at(i, x0)
    return P[off:]


def main():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = PI.build()
    dates, y, zlb = b["dates"], b["y"], b["zlb"]
    series = macro.load_fred()
    L = np.array([macro.macro_briefing(series, d)[0]["target_upper"] for d in dates], float)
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
        print(f"{name:<34} {r['ll']:>7.3f} {r['rps']:>6.3f} {r['ll_pre']:>7.3f} {r['rps_pre']:>7.3f} "
              f"{r['ll_post']:>7.3f} {r['rps_post']:>8.3f} {r['acc22']:>6} {r['acc_chg']:>5}", flush=True)

    sha, sca = S.anomalies(S.neutral_support(dates), dates, False)
    f_vote = np.stack([sca, zero, sha], 1)
    z = PI.zwf(H.gap(D.raw(D.projections(dates, fp.axis(fp.load_anchors()), CV.SETS["RATE75"]), dates), L))
    f_hd = np.stack([-z, zero, z], 1)
    P_v, P_h = S.forecast_exact(y, f_vote, zlb)[0], S.forecast_exact(y, f_hd, zlb)[0]

    print(f"{'':<34} {'LL full':>7} {'RPS':>6} {'LL pre':>7} {'RPS pre':>7} {'LL post':>7} {'RPS post':>8} "
          f"{'acc22+':>6} {'@chg':>5}")
    row("current forecast (reference)", b["P"])
    row("VOTE", P_v)
    row("HD", P_h)
    sc = full & ~np.isnan(P_v[:, 0])
    print(f"corr of P(hike) {np.corrcoef(P_v[sc, 2], P_h[sc, 2])[0, 1]:.2f}, "
          f"P(cut) {np.corrcoef(P_v[sc, 0], P_h[sc, 0])[0, 1]:.2f}")
    row("E1 equal average", (P_v + P_h) / 2)
    row("E2 joint tilt", forecast_joint(y, [f_vote, f_hd], zlb))

    ok = ~np.isnan(P_v[:, 0])
    llv = np.where(ok, -np.log(P_v[np.arange(len(idx)), idx] + 1e-12), 0.0)
    llh = np.where(ok, -np.log(P_h[np.arange(len(idx)), idx] + 1e-12), 0.0)
    pv, ph = P_v[np.arange(len(idx)), idx], P_h[np.arange(len(idx)), idx]
    E3, E4, ws = np.full((len(idx), 3), np.nan), np.full((len(idx), 3), np.nan), []
    for t in np.where(ok)[0]:
        a, c = llv[:t].sum(), llh[:t].sum()
        wv = 1.0 / (1.0 + np.exp(a - c))
        E3[t] = wv * P_v[t] + (1 - wv) * P_h[t]
        past = np.where(ok[:t])[0]
        w = (minimize_scalar(lambda w: -np.sum(np.log(w * pv[past] + (1 - w) * ph[past] + 1e-12)),
                             bounds=(0.0, 1.0), method="bounded").x if len(past) else 0.5)
        ws.append(w)
        E4[t] = w * P_v[t] + (1 - w) * P_h[t]
    row("E3 walk-forward BMA", E3)
    row("E4 walk-forward mixing weight", E4)
    print(f"      E4 weight on VOTE: first {ws[1]:.2f}, median {np.median(ws):.2f}, last {ws[-1]:.2f}")
    (PI.HIST / "exp27_ensemble.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
