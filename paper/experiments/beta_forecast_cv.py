"""EXPERIMENT 32 (design declared 2026-12-04 before any answer at a new beta is generated or scored):
choose the retrieval recency weight beta by LEAK-FREE walk-forward cross-validation of the published
forecast. Supersedes experiment 30 (likeness) and experiment 31 (Reuters stance) as the selection rule.

Retrieval score (retrieval_cv.retrieve_weighted): z(relevance) + beta * z(exp(-age / 2 yr)).
  BETAS = 0, 0.15, 0.45, 0.6, 1.5, inf
  The even-overlap grid of experiment 30 plus 0.6, the pre-committed setting the current answers were
  generated at (no new spend). inf (recency only) is run as beta = 1e6: recency decides, relevance only
  breaks ties.

For each beta: the 25 neutral questions are answered at every meeting exactly as now
(vote_battery.generate_battery_at: point-in-time corpus, briefing and roster; the canonical parse prompt),
and final_forecast.build gives the published forecast (50/50 vote + hawk-dove readings; lambda fit
walk-forward inside each reading).

Selection (nested walk-forward): at meeting t, each beta's forecast is scored by its log-loss over the
meetings before t that it forecast; the lowest wins and supplies the forecast at t. With fewer than
MIN_PAST earlier forecasts, beta = 0.6 (the pre-committed setting). Scored like Table 1: full record,
before / after the training cutoff.

The beta selected at the latest decided meeting is the one used throughout -- likeness, stance, the
hawk-dove index and the live forecast. Per-beta fixed-beta scores are reported as a hindsight diagnostic
only.

Run:  python paper/experiments/beta_forecast_cv.py      (~4 x 30k generations + parses, ~$25; cached)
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

import fomc_personas as fp                  # noqa: E402
from fomc_personas import macro             # noqa: E402
import probability_index as PI              # noqa: E402
import question_pool as Q                   # noqa: E402
import vote_battery as V                    # noqa: E402
import final_forecast as FF                 # noqa: E402

OUT = ROOT / "paper" / ".cache" / "history" / "exp32_beta_forecast_cv.json"
BETAS = (0.0, 0.15, 0.45, 0.6, 1.5, float("inf"))
DEFAULT, MIN_PAST, INF_AS = 0.6, 4, 1e6


def files_of(beta):
    if beta == 0.6:                                         # the original answers
        resp, parse = Q.POOL / "neutral", Q.POOL / "parse"
    else:
        resp, parse = Q.POOL / f"neutral_b{beta}", Q.POOL / f"parse_b{beta}"
    return lambda d: (resp / f"resp_{d}.json", {k: parse / f"neutral_{k}_{d}.json" for k in ("hike", "cut")})


def generate(beta):
    if beta == 0.6:
        return
    df = fp.load_chunks(embeddings="cached")
    bios = fp.load_bios()
    series = macro.load_fred()
    V.BETA = INF_AS if np.isinf(beta) else beta
    f = files_of(beta)
    dates = sorted(p.stem.split("_", 1)[1] for p in FF.RESP.glob("resp_*.json"))
    for d in dates:
        rp, pp = f(d)
        V.generate_battery_at(df, bios, series, Q.NEUTRAL, d, rp)
        for k, path in pp.items():
            V.parse_file(k, rp, path)
    print(f"  beta {beta}: {len(dates)} meetings generated", flush=True)


def main():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    for beta in BETAS:
        generate(beta)
    V.BETA = 0.6
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    builds = {beta: FF.build(files_of=files_of(beta)) for beta in BETAS}
    dates = builds[DEFAULT]["dates"]
    assert all(b["dates"] == dates for b in builds.values()), "beta runs cover different meetings"
    y = builds[DEFAULT]["y"]
    idx = np.array([PI.CLS.index(v) for v in y])
    ll = {beta: -np.log(np.clip(b["P"][np.arange(len(y)), idx], 1e-12, None)) for beta, b in builds.items()}

    P, chosen = np.full((len(y), 3), np.nan), [None] * len(y)
    for t in range(len(y)):
        if np.isnan(builds[DEFAULT]["P"][t]).any():
            continue
        past = [s for s in range(t) if not np.isnan(ll[DEFAULT][s])]
        if len(past) < MIN_PAST:
            beta = DEFAULT
        else:
            beta = min(BETAS, key=lambda b: (np.mean(ll[b][past]), b))
        chosen[t], P[t] = beta, builds[beta]["P"][t]

    full = np.array([d >= "2019" for d in dates])
    pre = full & np.array([d < PI.CUTOFF for d in dates])
    post = np.array([d >= PI.CUTOFF for d in dates])

    def scores(Pm):
        return {"ll_full": PI.logloss(Pm, y, full), "rps_full": PI.rps(Pm, y, full),
                "ll_pre": PI.logloss(Pm, y, pre), "ll_post": PI.logloss(Pm, y, post),
                "rps_post": PI.rps(Pm, y, post)}

    report = {"fixed_beta_hindsight": {str(b): scores(builds[b]["P"]) for b in BETAS},
              "walk_forward": scores(P),
              "chosen_path": {d: (None if c is None else str(c)) for d, c in zip(dates, chosen)},
              "selected_now": str(min(BETAS, key=lambda b: (np.nanmean(ll[b]), b)))}
    print(f"{'beta':>8} {'LL full':>8} {'RPS':>6} {'LL pre':>7} {'LL post':>8} {'RPS post':>9}   (fixed beta: hindsight)")
    for b in BETAS:
        s = report["fixed_beta_hindsight"][str(b)]
        print(f"{b:>8} {s['ll_full']:>8.3f} {s['rps_full']:>6.3f} {s['ll_pre']:>7.3f} {s['ll_post']:>8.3f} {s['rps_post']:>9.3f}")
    s = report["walk_forward"]
    print(f"{'WF-sel':>8} {s['ll_full']:>8.3f} {s['rps_full']:>6.3f} {s['ll_pre']:>7.3f} {s['ll_post']:>8.3f} {s['rps_post']:>9.3f}   (leak-free)")
    path = [c for c in chosen if c is not None]
    print("chosen beta by meeting:", " ".join(str(c) for c in path))
    print(f"selected at the latest meeting (used throughout): {report['selected_now']}")
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
