"""EXPERIMENT 21 (design declared before scoring; point-in-time caches): does asking more questions
help? Subsample the cached questions -- no new generations -- and trace forecast quality against the
number of questions k.

Families (every model: hazard prior over decision history since 2006 x exp(lambda * f), zero-lower-
bound rule, single lambda re-fit walk-forward, probability_index.with_history):
  HD15   hawk-dove index vs rate: committee mean projection of a k-subset of the 15 stance questions,
         gap to the rate (experiment 20 "S1 gap"), k = 1..15
  TP10   timing answers projected vs rate: a k-subset of the ten timing answers, gap to the rate
         (experiment 20 "S2 gap"), k = 1..10
  VOTE   parsed votes, member-debiased (canonical): k mirrored pairs (hike question i + cut question i),
         k = 1..5
For each k: every subset when there are at most N_SUB, otherwise N_SUB random subsets (seed fixed).
Reported per k: mean, 10th and 90th percentile of full-record (2019-26) log-loss and RPS; the
full-set value is the k = max row. Descriptive -- no subset is selected or reported as a result.

Run:  python paper/experiments/question_count.py
"""
import itertools
import json
import sys
from math import comb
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
import hawkdove_forecast as H              # noqa: E402
import vote_battery as V                   # noqa: E402

CACHE = ROOT / "paper" / ".cache"
BETA0 = CACHE / "retrieval_cv" / "beta0.0_tau2.0_pit"
N_SUB = 40
RNG = np.random.default_rng(0)
OUT = CACHE / "history" / "exp21_question_count.json"


def per_answer(dates, u, files):
    """{date: {member: array of per-question projections (nan for an empty answer)}} over the
    concatenated answer lists of `files(d)`."""
    out = {}
    for d in dates:
        rows = {}
        for f in files(d):
            for m, rs in json.loads(f.read_text()).items():
                rows.setdefault(m, []).extend(rs)
        out[d] = {}
        for m, rs in rows.items():
            v = np.full(len(rs), np.nan)
            ok = [i for i, r in enumerate(rs) if r]
            if ok:
                v[ok] = fp.embed([rs[i] for i in ok]) @ u
            out[d][m] = v
    return out


def subsets(n, k):
    if comb(n, k) <= N_SUB:
        return [list(c) for c in itertools.combinations(range(n), k)]
    return [sorted(RNG.choice(n, k, replace=False).tolist()) for _ in range(N_SUB)]


def main():
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = PI.build()
    dates, y = b["dates"], b["y"]
    series = macro.load_fred()
    L = np.array([macro.macro_briefing(series, d)[0]["target_upper"] for d in dates], float)
    u = fp.axis(fp.load_anchors())
    full = np.array([d >= "2019" for d in dates])
    zero = np.zeros(len(dates))

    def score(fmat):
        P, _ = PI.with_history(y, fmat, b["zlb"])
        return PI.logloss(P, y, full), PI.rps(P, y, full)

    def proj_family(pa, n):
        res = {}
        for k in range(1, n + 1):
            vals = []
            for sub in subsets(n, k):
                x = np.array([np.nanmean([np.nanmean(v[sub]) for v in pa[d].values()
                                          if not np.all(np.isnan(v[sub]))]) for d in dates])
                z = PI.zwf(H.gap(x, L))
                vals.append(score(np.stack([-z, zero, z], 1)))
            res[k] = vals
            print(f"    k={k} done", flush=True)
        return res

    results = {}
    print("projecting answers ...")
    hd = per_answer(dates, u, lambda d: [BETA0 / f"resp_{d}.json"])
    results["HD15 (15 stance q, vs rate)"] = proj_family(hd, 15)
    tp = per_answer(dates, u, lambda d: [V.CUT_CACHE / f"resp_{d}.json", V.HIKE_CACHE / f"resp_{d}.json"])
    results["TP10 (10 timing answers, vs rate)"] = proj_family(tp, 10)

    parses = {d: {k: json.loads((V.PARSE_CACHE / f"{k}_{d}.json").read_text()) for k in ("hike", "cut")}
              for d in dates}
    vote = {}
    for k in range(1, 6):
        vals = []
        for sub in subsets(5, k):
            sup = {}
            for d in dates:
                row = {}
                for direction in ("hike", "cut"):
                    for m, qs in parses[d][direction].items():
                        clear = [qs[str(i)] for i in sub if qs.get(str(i), "unclear") != "unclear"]
                        if clear:
                            row.setdefault(m, {})[direction] = float(np.mean([v == "support" for v in clear]))
                sup[d] = {m: (v.get("hike", np.nan), v.get("cut", np.nan)) for m, v in row.items()}
            sha, sca = PI.anomaly_series(sup, dates)
            vals.append(score(np.stack([sca, zero, sha], 1)))
        vote[k] = vals
    results["VOTE (k mirrored pairs, member-debiased)"] = vote

    summary = {}
    for fam, res in results.items():
        print(f"--- {fam} ---\n  {'k':>3} {'n sub':>5} {'LL mean':>8} {'p10':>6} {'p90':>6} {'RPS mean':>9}")
        summary[fam] = {}
        for k, vals in res.items():
            ll = np.array([v[0] for v in vals]); rp = np.array([v[1] for v in vals])
            summary[fam][k] = {"n": len(vals), "ll_mean": ll.mean(), "ll_p10": np.percentile(ll, 10),
                               "ll_p90": np.percentile(ll, 90), "rps_mean": rp.mean()}
            print(f"  {k:>3} {len(vals):>5} {ll.mean():>8.3f} {np.percentile(ll, 10):>6.3f} "
                  f"{np.percentile(ll, 90):>6.3f} {rp.mean():>9.3f}")
    OUT.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
