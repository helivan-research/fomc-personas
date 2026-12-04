"""EXPERIMENT 28 (fixed ablations of the published forecast; diagnostics, no selection): what does each
part of paper/experiments/final_forecast.py contribute? Each row changes ONE thing and keeps the rest;
every row is the 50/50 average of the vote and hawk-dove readings unless it says otherwise.

  published                       final_forecast.build()
  vote reading only / hawk-dove reading only
  no member debiasing (vote)      raw committee hike / cut shares instead of anomalies
  no gap to the rate (hawk-dove)  walk-forward z-scored committee projection, no rate residual
  no run-length in the prior      hazard prior by previous decision only
  menu lambda                     lambda from probability_index.LAMBDA_GRID instead of the exact fit
  hike/cut pairs, not neutral     both readings from the 5 canonical cut/hike question pairs
  persona signal removed          the hazard prior alone

Run:  python paper/experiments/ablations_final.py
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
import hawkdove_forecast as H              # noqa: E402
import vote_battery as V                   # noqa: E402
import final_forecast as FF                # noqa: E402
import simplify as S                       # noqa: E402

OUT = PI.HIST / "exp28_ablations.json"


def main():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = FF.build()
    dates, y = b["dates"], b["y"]
    series = macro.load_fred()
    L = np.array([macro.macro_briefing(series, d)[0]["target_upper"] for d in dates], float)
    zlb = PI.zlb_flags(dates, series)
    zero = np.zeros(len(dates))
    full = np.array([d >= "2019" for d in dates])
    pre = full & np.array([d < PI.CUTOFF for d in dates])
    post = np.array([d >= PI.CUTOFF for d in dates])
    u = fp.axis(fp.load_anchors())

    def vote_f(support, debias=True):
        if debias:
            sha, sca = S.anomalies(support, dates, defaults=False)
        else:
            sha = np.array([np.nanmean([v[0] for v in support[d].values()]) for d in dates])
            sca = np.array([np.nanmean([v[1] for v in support[d].values()]) for d in dates])
        return np.stack([sca, zero, sha], 1)

    def hd_f(x, gap=True):
        z = PI.zwf(H.gap(x, L) if gap else x)
        return np.stack([-z, zero, z], 1)

    fit = lambda f, **kw: S.forecast_exact(y, f, zlb, **kw)[0]
    x_neut = np.array([FF.committee_projection(FF.backtest_files(d)[0], u) for d in dates])
    f_vote, f_hd = vote_f(b["support"]), hd_f(x_neut)

    rows = {
        "published (average)": b["P"],
        "vote reading only": b["P_vote"],
        "hawk-dove reading only": b["P_hd"],
        "no member debiasing (vote)": (fit(vote_f(b["support"], debias=False)) + b["P_hd"]) / 2,
        "no gap to the rate (hawk-dove)": (b["P_vote"] + fit(hd_f(x_neut, gap=False))) / 2,
        "no run-length in the prior": (fit(f_vote, buckets=False) + fit(f_hd, buckets=False)) / 2,
        "menu lambda": (PI.with_history(y, f_vote, zlb)[0] + PI.with_history(y, f_hd, zlb)[0]) / 2,
    }
    pairs = {d: {} for d in dates}
    resp_pairs = {}
    for d in dates:
        for direction in ("hike", "cut"):
            parsed = json.loads((V.PARSE_CACHE / f"{direction}_{d}.json").read_text())
            for m, qs in parsed.items():
                clear = [v for v in qs.values() if v != "unclear"]
                if clear:
                    pairs[d].setdefault(m, {})[direction] = float(np.mean([v == "support" for v in clear]))
        pairs[d] = {m: (v.get("hike", np.nan), v.get("cut", np.nan)) for m, v in pairs[d].items()}
        ans = {}
        for cdir in (V.CUT_CACHE, V.HIKE_CACHE):
            for m, rs in json.loads((cdir / f"resp_{d}.json").read_text()).items():
                ans.setdefault(m, []).extend(r for r in rs if r)
        resp_pairs[d] = float(np.mean([(fp.embed(rs) @ u).mean() for rs in ans.values() if rs]))
    x_pairs = np.array([resp_pairs[d] for d in dates])
    rows["hike/cut pairs, not neutral"] = (fit(vote_f(pairs)) + fit(hd_f(x_pairs))) / 2
    rows["persona signal removed"] = fit(np.zeros((len(dates), 3)))

    report = {}
    print(f"{'':<34} {'LL full':>7} {'RPS':>6} {'LL pre':>7} {'RPS pre':>7} {'LL post':>7} {'RPS post':>8}")
    for name, P in rows.items():
        r = {"ll": PI.logloss(P, y, full), "rps": PI.rps(P, y, full), "ll_pre": PI.logloss(P, y, pre),
             "rps_pre": PI.rps(P, y, pre), "ll_post": PI.logloss(P, y, post), "rps_post": PI.rps(P, y, post)}
        report[name] = r
        print(f"{name:<34} {r['ll']:>7.3f} {r['rps']:>6.3f} {r['ll_pre']:>7.3f} {r['rps_pre']:>7.3f} "
              f"{r['ll_post']:>7.3f} {r['rps_post']:>8.3f}", flush=True)
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
