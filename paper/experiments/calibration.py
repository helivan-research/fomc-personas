"""Figure 4(c): calibration of the published forecast (final_forecast.build) over the scored meetings.

Each meeting's 3-way forecast is split into its three one-vs-rest forecasts ("cut?", "hold?", "hike?"),
pooled (55 meetings x 3 = 165 pairs) and binned into NBINS equal-width probability bins.
  Consistency band   5-95% of each bin's observed frequency when outcomes are drawn from the forecast
                     itself (Broecker & Smith 2007); the 3 pairs of a meeting are drawn together.
  Spiegelhalter z    binning-free calibration test; p from the same draws (two-sided).
  Cox regression     outcome ~ intercept + slope * logit(forecast); calibrated = (0, 1). 95% CIs from a
                     bootstrap over meetings (the 3 pairs of a meeting resampled together).
  Hosmer-Lemeshow    10 groups by forecast; chi2(8) -- treats the 165 pairs as independent (optimistic).

Run:  python paper/experiments/calibration.py      (no API calls; cached answers)
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent.parent.parent
for p in (ROOT, ROOT / "paper", ROOT / "paper" / "experiments"):
    sys.path.insert(0, str(p))

OUT = ROOT / "paper" / ".cache" / "history" / "calibration.json"
NBINS, NSIM, NBOOT, SEED = 10, 20000, 2000, 0


def pairs(P, Y):
    """The pooled one-vs-rest forecasts and outcomes; P is (meetings, 3) in cut/hold/hike order."""
    return P.ravel(), np.eye(3)[Y].ravel()


def draw(P, rng):
    """Outcomes drawn from the forecast itself, one per meeting."""
    return (rng.random(len(P))[:, None] > np.cumsum(P, 1)).sum(1).clip(0, 2)


def spiegelhalter(p, o):
    return np.sum((o - p) * (1 - 2 * p)) / np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cox(p, o):
    x = _logit(p)
    nll = lambda t: -np.sum(o * (t[0] + t[1] * x) - np.logaddexp(0, t[0] + t[1] * x))
    return optimize.minimize(nll, [0.0, 1.0]).x


def reliability(P, Y, nbins=NBINS, nsim=NSIM, seed=SEED):
    """Per-bin mean forecast, observed frequency, count and 5-95% consistency band; Spiegelhalter p."""
    rng = np.random.default_rng(seed)
    p, o = pairs(P, Y)
    b = np.clip((p * nbins).astype(int), 0, nbins - 1)
    sims = np.array([pairs(P, draw(P, rng))[1] for _ in range(nsim)])
    z = spiegelhalter(p, o)
    pz = float((np.abs([spiegelhalter(p, s) for s in sims]) >= abs(z)).mean())
    bins = []
    for k in range(nbins):
        m = b == k
        if m.any():
            lo, hi = np.percentile(sims[:, m].mean(1), [5, 95])
            bins.append({"bin": k, "n": int(m.sum()), "forecast": float(p[m].mean()),
                         "observed": float(o[m].mean()), "band": [float(lo), float(hi)]})
    return {"n": int(len(p)), "meetings": int(len(Y)), "spiegelhalter_z": float(z), "spiegelhalter_p": pz,
            "bins": bins}


def regression(P, Y, nboot=NBOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    p, o = pairs(P, Y)
    a, s = cox(p, o)
    boot = np.array([cox(*pairs(P[i], Y[i])) for i in (rng.integers(0, len(Y), len(Y)) for _ in range(nboot))])
    (alo, slo), (ahi, shi) = np.percentile(boot, [2.5, 97.5], axis=0)
    grp = np.array_split(np.argsort(p, kind="stable"), 10)
    hl = sum((o[g].sum() - p[g].sum()) ** 2 / (p[g].sum() * (1 - p[g].mean())) for g in grp)
    return {"cox_intercept": float(a), "cox_intercept_ci": [float(alo), float(ahi)],
            "cox_slope": float(s), "cox_slope_ci": [float(slo), float(shi)],
            "hosmer_lemeshow_chi2": float(hl), "hosmer_lemeshow_p": float(stats.chi2.sf(hl, 8))}


def forecast():
    """The published forecast at the scored meetings: P (cut/hold/hike) and realized class index."""
    from fomc_personas import macro
    import final_forecast as FF
    import probability_index as PI
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = FF.build()
    ok = ~np.isnan(b["P"][:, 0])
    dates = [d for d, k in zip(b["dates"], ok) if k]
    return dates, b["P"][ok], np.array([PI.CLS.index(v) for v in np.array(b["y"])[ok]])


def main():
    warnings.filterwarnings("ignore")
    dates, P, Y = forecast()
    rep = {"dates": dates, **reliability(P, Y), **regression(P, Y)}
    print(f"{rep['meetings']} meetings, {rep['n']} one-vs-rest forecasts, {NBINS} bins")
    for r in rep["bins"]:
        print(f"  bin {r['bin']}: n={r['n']:3d}  forecast {r['forecast']:.2f}  observed {r['observed']:.2f}"
              f"  band {r['band'][0]:.2f}-{r['band'][1]:.2f}")
    print(f"Spiegelhalter z={rep['spiegelhalter_z']:.2f}  p={rep['spiegelhalter_p']:.2f}")
    print(f"Cox intercept {rep['cox_intercept']:.2f} [{rep['cox_intercept_ci'][0]:.2f}, {rep['cox_intercept_ci'][1]:.2f}]"
          f"  slope {rep['cox_slope']:.2f} [{rep['cox_slope_ci'][0]:.2f}, {rep['cox_slope_ci'][1]:.2f}]")
    print(f"Hosmer-Lemeshow chi2={rep['hosmer_lemeshow_chi2']:.1f}  p={rep['hosmer_lemeshow_p']:.2f}  (pairs as independent)")
    OUT.write_text(json.dumps(rep, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
