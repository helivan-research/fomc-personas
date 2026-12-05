"""Table 1 "Single vote" / "Single stance": each reading of final_forecast built from ONE neutral question
at a time -- same answers and machinery (VOTE: parse, member debiasing; HD: axis projection, gap to the
rate, walk-forward z; both: exact-MLE lambda) -- scored for each of the 25 questions and averaged (also
median, 10th-90th percentile); likewise their 50/50 average from one question. No selection.

Run:  python paper/experiments/single_question.py      (no API calls; cached answers)
"""
import json
import sys, warnings
from pathlib import Path
R = str(Path(__file__).resolve().parent.parent.parent)
sys.path[:0] = [R, R + "/paper", R + "/paper/experiments"]
warnings.filterwarnings("ignore")
import numpy as np
from fomc_personas import macro
import probability_index as PI, final_forecast as FF, simplify as S, question_pool as Q
macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
b = FF.build(); dates, y = b["dates"], b["y"]
series = macro.load_fred(); zlb = PI.zlb_flags(dates, series); zero = np.zeros(len(dates))
full = np.array([d >= "2019" for d in dates]); pre = full & np.array([d < PI.CUTOFF for d in dates])
post = np.array([d >= PI.CUTOFF for d in dates])
turn = np.isin(dates, ["2022-03-16", "2024-09-18", "2025-09-17", "2026-09-16"])
items = Q.load_vote_items(dates)
def support(qs):
    out = {}
    for d in dates:
        out[d] = {}
        for m in items["NEUT0"][d]:
            lab = []
            for q in qs:
                h, c = items[f"NEUT{q}"][d].get(m, (np.nan, np.nan))
                if h == 1 and c != 1: lab.append(1)
                elif c == 1 and h != 1: lab.append(-1)
                elif h == 0 and c == 0: lab.append(0)
            if lab:
                lab = np.array(lab); out[d][m] = (float(np.mean(lab == 1)), float(np.mean(lab == -1)))
    return out
def P_of(qs):
    sha, sca = S.anomalies(support(qs), dates, defaults=False)
    return S.forecast_exact(y, np.stack([sca, zero, sha], 1), zlb)[0]
def sc(P): return [PI.logloss(P, y, full), PI.rps(P, y, full), PI.logloss(P, y, pre), PI.rps(P, y, pre),
                   PI.logloss(P, y, post), PI.rps(P, y, post), PI.rps(P, y, turn)]
rows = np.array([sc(P_of([q])) for q in range(len(Q.NEUTRAL))])
print("check all-25:", np.round(sc(P_of(range(25))), 3))
print("mean  ", np.round(rows.mean(0), 3)); print("median", np.round(np.median(rows, 0), 3))
print("p10   ", np.round(np.percentile(rows, 10, 0), 3)); print("p90   ", np.round(np.percentile(rows, 90, 0), 3))
best = rows[:, 0].argmin(); print("best q", best, np.round(rows[best], 3), Q.NEUTRAL[best])
import json as _json
import fomc_personas as fp
import hawkdove_forecast as H
u = fp.axis(fp.load_anchors())
L = np.array([macro.macro_briefing(series, d)[0]["target_upper"] for d in dates], float)
cube = np.full((len(dates), len(Q.NEUTRAL)), np.nan)
for i, d in enumerate(dates):
    rows_d = []
    for rs in _json.loads((FF.RESP / f"resp_{d}.json").read_text()).values():
        v = np.full(len(Q.NEUTRAL), np.nan)
        ok = [j for j, r in enumerate(rs[:len(Q.NEUTRAL)]) if r]
        if ok:
            v[ok] = fp.embed([rs[j] for j in ok]) @ u
        rows_d.append(v)
    cube[i] = np.nanmean(np.vstack(rows_d), axis=0)
def HD_of(q):
    z = PI.zwf(H.gap(cube[:, q], L))
    return S.forecast_exact(y, np.stack([-z, zero, z], 1), zlb)[0]
hd_P = [HD_of(q) for q in range(len(Q.NEUTRAL))]
v_P = [P_of([q]) for q in range(len(Q.NEUTRAL))]
hd_rows = np.array([sc(P) for P in hd_P]); both_rows = np.array([sc((a + b_) / 2) for a, b_ in zip(v_P, hd_P)])
for tag, r in (("stance", hd_rows), ("both", both_rows)):
    print(tag, "mean  ", np.round(r.mean(0), 3), " median", np.round(np.median(r, 0), 3))
names = ["ll_full", "rps_full", "ll_pre", "rps_pre", "ll_post", "rps_post", "rps_turns"]
(Path(R) / "paper/.cache/history/single_question.json").write_text(json.dumps(
    {tag: {"mean": dict(zip(names, r.mean(0).tolist())), "median": dict(zip(names, np.median(r, 0).tolist())),
           "per_question": r.tolist()} for tag, r in (("vote", rows), ("stance", hd_rows), ("both", both_rows))},
    indent=1))
