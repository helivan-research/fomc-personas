"""EXPERIMENT 15 (declared before scoring): the hawk-dove method applied to the timing questions.

The vote-share index (experiment 4) asks meeting-specific questions and turns each answer into a
vote with a second LLM call. This experiment keeps the hawk-dove index's method end to end --
embed each persona answer and project it onto the fixed hawk-dove anchor axis -- and changes only
the questions: the ten cached timing answers (five cut + five mirrored hike questions, recency
retrieval beta=0.6/tau=2yr, final snapshot). No parsing call.

FIXED before scoring:
  S2  committee mean projection of all ten answers per member; f = [-z, 0, +z], z = walk-forward z.
  S3  member-debiased: each member's mean projection minus that member's own expanding trailing
      mean (members with fewer than MIN_HIST earlier meetings omitted), committee mean, then as S2.
  References: S0 canonical vote-share forecast; S1 hawk-dove index (15-question battery, beta=0).
  All models: hazard prior over decision history since 2006, zero-lower-bound rule, single weight
  re-fit walk-forward (probability_index.with_history).
Selection between S2 and S3: full-record (2019-26) log-loss. Also reported: Table-1 columns,
P(realized) at the four turns, d' hike-hold and cut-hold of the index by decision (2022-26).

Run:  python paper/experiments/timing_projection.py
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

CACHE = ROOT / "paper" / ".cache"
DIRS = [CACHE / "cut_battery_b0.6", CACHE / "hike_battery_b0.6"]
BETA0 = CACHE / "retrieval_cv" / "beta0.0_tau2.0_pit"
TURNS = ("2022-03-16", "2024-09-18", "2025-09-17", "2026-09-16")


def member_projections(dates, u):
    """{date: {member: mean projection of that member's timing answers}}."""
    out = {}
    for d in dates:
        ans = {}
        for dr in DIRS:
            for m, rs in json.loads((dr / f"resp_{d}.json").read_text()).items():
                ans.setdefault(m, []).extend(r for r in rs if r)
        out[d] = {m: float((fp.embed(rs) @ u).mean()) for m, rs in ans.items() if rs}
    return out


def debiased(proj, dates):
    hist, x = {}, []
    for d in dates:
        a = [v - np.mean(hist[m]) for m, v in proj[d].items() if len(hist.get(m, [])) >= PI.MIN_HIST]
        x.append(np.mean(a) if a else 0.0)
        for m, v in proj[d].items():
            hist.setdefault(m, []).append(v)
    return np.array(x)


def dprime(x, y, a, b):
    xa, xb = x[y == a], x[y == b]
    return (xa.mean() - xb.mean()) / np.sqrt((xa.var(ddof=1) + xb.var(ddof=1)) / 2)


def main():
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = PI.build()
    dates, y = b["dates"], b["y"]
    u = fp.axis(fp.load_anchors())
    proj = member_projections(dates, u)
    raw = np.array([np.mean(list(proj[d].values())) for d in dates])
    hd = np.array([float(fp.embed([r for rs in json.loads((BETA0 / f"resp_{d}.json").read_text()).values()
                                   for r in rs if r]).mean(0) @ u) for d in dates])
    series = {"S1 hawk-dove (15q, beta=0)": hd, "S2 timing projection": raw,
              "S3 timing projection, debiased": debiased(proj, dates)}

    full = np.array([d >= "2019" for d in dates])
    m22 = np.array(["2022" <= d < "2026" for d in dates])
    m26 = np.array([d >= "2026" for d in dates])
    post = np.array([d >= "2024" for d in dates])
    turns = np.array([d in TURNS for d in dates])
    win = np.array([d >= "2022" for d in dates])
    hdr = (f"{'model':<34} {'LL full':>7} {'RPS':>6} {'LL22-25':>7} {'RPS':>6} {'LL26':>6} "
           f"{'turns':>6} {'post':>6} {'d hk-hd':>7} {'d ct-hd':>7}")
    print(hdr)

    def row(name, P, x=None):
        dp = (f"{dprime(x[win], y[win], 1, 0):>7.2f} {dprime(x[win], y[win], 0, -1):>7.2f}"
              if x is not None else f"{'':>7} {'':>7}")
        print(f"{name:<34} {PI.logloss(P, y, full):>7.3f} {PI.rps(P, y, full):>6.3f} "
              f"{PI.logloss(P, y, m22):>7.3f} {PI.rps(P, y, m22):>6.3f} {PI.logloss(P, y, m26):>6.3f} "
              f"{PI.rps(P, y, turns):>6.3f} {PI.rps(P, y, post):>6.3f} {dp}")
        print("      turns P(realized): " + "  ".join(
            f"{t[:7]} {P[dates.index(t), PI.CLS.index(y[dates.index(t)])]:.2f}" for t in TURNS))

    row("S0 vote shares (canonical)", b["P"])
    for name, x in series.items():
        z = PI.zwf(x)
        P, lams = PI.with_history(y, np.stack([-z, np.zeros(len(z)), z], axis=1), b["zlb"])
        row(name + f" [w={lams[-1]:g}]", P, x)
        np.save(CACHE / "history" / f"exp15_{name.split()[0]}.npy", x)


if __name__ == "__main__":
    main()
