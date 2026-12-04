"""EXPERIMENT 19 (design declared before scoring; point-in-time caches, fomc-personas 0a0ea32): is the
forecast's gain the MEMBER DEBIASING -- each member's signal minus that member's own trailing mean --
rather than the read-out (parsed votes vs hawk-dove projection)?

Fixed ablation pairs (no selection among rows). Every model: hazard prior over decision history since
2006 x exp(lambda * f), zero-lower-bound rule, single lambda re-fit walk-forward
(probability_index.with_history).

Parsed votes (s_hike, s_cut = committee support shares from the parsed batteries), f = [cut, 0, hike]:
  V-raw     committee mean shares, no normalization
  V-comm    committee mean shares, walk-forward z-scored per direction (committee-level normalization)
  V-member  canonical: each member's share minus their own trailing mean, then committee mean
Hawk-dove projections onto the fixed anchor axis (walk-forward z-scored):
  S1        15 stance questions (beta=0), committee mean projection, f = [-z, 0, z]       raw / member
  S2        all ten timing answers, committee mean projection, f = [-z, 0, z]             raw / member
  A-split   the vote design read through the axis: hike-battery answers and cut-battery answers
            projected separately; f = [-z(cut-answer projection), 0, +z(hike-answer projection)]
                                                                                        raw / member
"member" = each member's projection minus that member's own expanding trailing mean (members with
fewer than probability_index.MIN_HIST earlier meetings omitted), then committee mean.

Run:  python paper/experiments/debias_ablation.py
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

CACHE = ROOT / "paper" / ".cache"
BETA0 = CACHE / "retrieval_cv" / "beta0.0_tau2.0_pit"
DIRS = {"cut": CACHE / "cut_battery_b0.6", "hike": CACHE / "hike_battery_b0.6"}
TURNS = TP.TURNS


def projections(dates, u, dirs):
    """{date: {member: mean projection of that member's answers in the given cache dirs}}."""
    out = {}
    for d in dates:
        ans = {}
        for dr in dirs:
            for m, rs in json.loads((dr / f"resp_{d}.json").read_text()).items():
                ans.setdefault(m, []).extend(r for r in rs if r)
        out[d] = {m: float((fp.embed(rs) @ u).mean()) for m, rs in ans.items() if rs}
    return out


def raw(proj, dates):
    return np.array([np.mean(list(proj[d].values())) for d in dates])


def main():
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = PI.build()
    dates, y = b["dates"], b["y"]
    sup, _ = PI.load_support()
    u = fp.axis(fp.load_anchors())

    full = np.array([d >= "2019" for d in dates])
    m22 = np.array(["2022" <= d < "2026" for d in dates])
    m26 = np.array([d >= "2026" for d in dates])
    post = np.array([d >= "2024" for d in dates])
    turns = np.array([d in TURNS for d in dates])
    win = np.array([d >= "2022" for d in dates])
    chg = np.concatenate([[False], y[1:] != y[:-1]])

    def acc(P, m):
        ok = m & ~np.isnan(P[:, 0])
        pred = np.array(PI.CLS)[np.argmax(np.nan_to_num(P, nan=-1), 1)]
        return f"{int((pred[ok] == y[ok]).sum())}/{int(ok.sum())}"

    def row(name, fmat):
        P, lams = PI.with_history(y, fmat, b["zlb"])
        print(f"{name:<24} {PI.logloss(P, y, full):>7.3f} {PI.rps(P, y, full):>6.3f} "
              f"{PI.logloss(P, y, m22):>7.3f} {PI.logloss(P, y, m26):>6.3f} {PI.rps(P, y, turns):>6.3f} "
              f"{PI.rps(P, y, post):>6.3f} {acc(P, win):>6} {acc(P, win & chg):>5}  lam={lams[-1]:g}   "
              + " ".join(f"{P[dates.index(t), PI.CLS.index(y[dates.index(t)])]:.2f}" for t in TURNS))

    zero = np.zeros(len(dates))
    sym = lambda x: np.stack([-PI.zwf(x), zero, PI.zwf(x)], 1)
    print(f"{'':<24} {'LL full':>7} {'RPS':>6} {'LL22-25':>7} {'LL26':>6} {'turns':>6} {'post':>6} "
          f"{'acc22+':>6} {'@chg':>5}           P(realized) at turns 22-03 24-09 25-09 26-09")

    print("--- parsed votes ---")
    sh = np.array([np.nanmean([v[0] for v in sup[d].values()]) for d in dates])
    sc = np.array([np.nanmean([v[1] for v in sup[d].values()]) for d in dates])
    row("V-raw", np.stack([sc, zero, sh], 1))
    row("V-comm", np.stack([PI.zwf(sc), zero, PI.zwf(sh)], 1))
    row("V-member (canonical)", np.stack([b["sca"], zero, b["sha"]], 1))

    print("--- hawk-dove projections ---")
    p1 = projections(dates, u, [BETA0])
    p2 = projections(dates, u, list(DIRS.values()))
    ph, pc = projections(dates, u, [DIRS["hike"]]), projections(dates, u, [DIRS["cut"]])
    row("S1 raw", sym(raw(p1, dates)))
    row("S1 member", sym(TP.debiased(p1, dates)))
    row("S2 raw", sym(raw(p2, dates)))
    row("S2 member", sym(TP.debiased(p2, dates)))
    for tag, fh, fc in (("raw", raw(ph, dates), raw(pc, dates)),
                        ("member", TP.debiased(ph, dates), TP.debiased(pc, dates))):
        row(f"A-split {tag}", np.stack([-PI.zwf(fc), zero, PI.zwf(fh)], 1))


if __name__ == "__main__":
    main()
