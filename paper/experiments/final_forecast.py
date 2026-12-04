"""The published forecast: the equal-weight average of two readings of the same persona answers
(experiment 27, combination E1 -- no fitted weight). Every persona answers the 25 neutral rate
questions of experiment 22 ("cut, hold, or hike?"); both readings use those answers:

  VOTE  each answer read once as cut / hold / hike; each member's hike and cut shares minus that
        member's own average so far (members with fewer than probability_index.MIN_HIST earlier
        meetings omitted); committee mean
  HD    the same answers projected onto the fixed hawk-dove anchor axis; committee mean of each member's
        mean projection; gap to the rate (residual of a walk-forward OLS on the rate level); walk-forward
        z-score; f = [-z, 0, z]
Each reading tilts the run-length hazard prior over decision history since 2006 (zero-lower-bound rule)
with its own lambda, fit exactly by maximum likelihood on earlier meetings; P = (P_VOTE + P_HD) / 2.
Retrieval recency weight BETA = 1.5 (z(relevance) + beta * z(recency)), chosen by likeness (experiment 30,
declared rule) and confirmed by stance recovery against Reuters (experiment 31); answers at other betas,
and a leak-free walk-forward choice among them (experiment 32), are in paper/experiments/beta_forecast_cv.py.

Run:  python paper/experiments/final_forecast.py      (backtest summary)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
for p in (ROOT, ROOT / "paper", ROOT / "paper" / "experiments"):
    sys.path.insert(0, str(p))

import fomc_personas as fp                 # noqa: E402
from fomc_personas.persona import BETA as PBETA, TAU as PTAU   # noqa: E402
from fomc_personas import macro            # noqa: E402
import probability_index as PI            # noqa: E402
import hawkdove_forecast as H              # noqa: E402
import question_pool as Q                  # noqa: E402
import simplify as S                       # noqa: E402

QUESTIONS = Q.NEUTRAL
BETA = PBETA                     # retrieval recency weight (1.5)
RESP = Q.POOL / f"neutral_b{BETA}"         # resp_{date}.json: {member: [answer per question]}
PARSE = Q.POOL / f"parse_b{BETA}"          # neutral_{hike|cut}_{date}.json: support/oppose/unclear


def backtest_files(d):
    """(response file, {direction: parse file}) for a decided meeting."""
    return RESP / f"resp_{d}.json", {k: PARSE / f"neutral_{k}_{d}.json" for k in ("hike", "cut")}


def three_way(parse):
    """{member: (hike share, cut share)} from the neutral parses: support cut -> cut, support hike ->
    hike, opposes both -> hold; unclear skipped."""
    h, c = (json.loads(Path(parse[k]).read_text()) for k in ("hike", "cut"))
    out = {}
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
            out[m] = (float(np.mean(labels == 1)), float(np.mean(labels == -1)))
    return out


def committee_projection(resp, u):
    """Committee mean of each member's mean projection of their answers onto the axis."""
    ans = {m: [r for r in rs if r] for m, rs in json.loads(Path(resp).read_text()).items()}
    return float(np.mean([(fp.embed(rs) @ u).mean() for rs in ans.values() if rs]))


def build(pending=None, files_of=None):
    """Backtest over every decided meeting, plus (optionally) one undecided meeting appended at the end:
    pending = {"date": d, "resp": path, "parse": {"hike": path, "cut": path}}.
    Each forecast uses only meetings before it, so the pending meeting's placeholder outcome never
    enters its own forecast."""
    files_of = files_of or backtest_files
    series = macro.load_fred()
    dec = macro.decisions(series)
    dates = [d for d in macro.FOMC_MEETINGS if dec[d]["bps"] is not None
             and all(f.exists() for f in [files_of(d)[0], *files_of(d)[1].values()])]
    files = {d: files_of(d) for d in dates}
    y = [int(np.sign(dec[d]["bps"])) for d in dates]
    if pending:
        dates = dates + [pending["date"]]
        files[pending["date"]] = (pending["resp"], pending["parse"])
        y.append(0)
    y = np.array(y)
    L = np.array([macro.macro_briefing(series, d)[0]["target_upper"] for d in dates], float)
    zlb = PI.zlb_flags(dates, series)
    zero = np.zeros(len(dates))

    support = {d: three_way(files[d][1]) for d in dates}
    sha, sca = S.anomalies(support, dates, defaults=False)
    P_vote, lam_vote = S.forecast_exact(y, np.stack([sca, zero, sha], 1), zlb)

    u = fp.axis(fp.load_anchors())
    x = np.array([committee_projection(files[d][0], u) for d in dates])
    z = PI.zwf(H.gap(x, L))
    P_hd, lam_hd = S.forecast_exact(y, np.stack([-z, zero, z], 1), zlb)

    return {"dates": dates, "y": y, "dec": dec, "support": support, "P": (P_vote + P_hd) / 2,
            "P_vote": P_vote, "P_hd": P_hd, "lam_vote": lam_vote, "lam_hd": lam_hd}


def main():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = build()
    dates, y = b["dates"], b["y"]
    full = np.array([d >= "2019" for d in dates])
    pre = full & np.array([d < PI.CUTOFF for d in dates])
    post = np.array([d >= PI.CUTOFF for d in dates])
    for name in ("P", "P_vote", "P_hd"):
        P = b[name]
        print(f"{name:<7} LL full {PI.logloss(P, y, full):.3f}  RPS {PI.rps(P, y, full):.3f}  "
              f"LL pre {PI.logloss(P, y, pre):.3f}  LL post {PI.logloss(P, y, post):.3f}  "
              f"RPS post {PI.rps(P, y, post):.3f}")


if __name__ == "__main__":
    main()
