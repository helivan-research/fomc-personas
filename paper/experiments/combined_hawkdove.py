"""EXPERIMENT 18 (menu and selection rule declared before scoring; caches regenerated with point-in-time
briefings, fomc-personas 0a0ea32): add one hawk-dove channel to the canonical vote-share forecast.

Experiment 14 combined the votes with the 15-question index level only (C2), on the earlier caches.
Experiment 16's best hawk-dove forecast came from a different signal -- the ten timing answers
projected onto the axis, as a gap to the rate (S2 M4) -- and was never combined with the votes.

Channels (projections onto the fixed hawk-dove anchor axis; S1/S2 saved by experiment 15; features as
in experiment 16, walk-forward z-scored, entered as f = [-z, 0, +z]):
  K1  votes + S1 level      (= experiment 14 C2)
  K2  votes + S1 gap to rate
  K3  votes + S2 level
  K4  votes + S2 gap to rate
Forecast: hazard prior over decision history since 2006 x exp(lambda * f_votes + mu * f_hd), zero-lower-
bound rule; (lambda, mu) re-fit walk-forward on past meetings (grid probability_index.LAMBDA_GRID^2).

RESULTS are hindsight-free selections over {canonical, K1..K4}:
  WF   at meeting t, the variant with lowest log-loss on its forecasts before t
  LOO  at meeting t, the variant with lowest log-loss on all forecast meetings != t
Single-variant rows are diagnostics, not results.

Run:  python paper/experiments/timing_projection.py   (refreshes exp15_S*.npy)
      python paper/experiments/combined_hawkdove.py
"""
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

from fomc_personas import macro            # noqa: E402
import probability_index as PI            # noqa: E402
import hawkdove_forecast as H              # noqa: E402

HIST = ROOT / "paper" / ".cache" / "history"
TURNS = H.TURNS


def main():
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = PI.build()
    dates, y_cur = b["dates"], b["y"]
    series = macro.load_fred()
    L = np.array([macro.macro_briefing(series, d)[0]["target_upper"] for d in dates], float)

    y, zlb, off = PI.history_context(y_cur, b["zlb"])
    start = off + PI.START
    pad = lambda F: np.concatenate([np.zeros((off, 3)), F])
    sym = lambda z: np.stack([-z, np.zeros(len(z)), z], 1)
    F_vote = pad(np.stack([b["sca"], np.zeros(len(dates)), b["sha"]], axis=1))
    S1, S2 = np.load(HIST / "exp15_S1.npy"), np.load(HIST / "exp15_S2.npy")
    chans = {"K1 votes + S1 level": PI.zwf(S1), "K2 votes + S1 gap": PI.zwf(H.gap(S1, L)),
             "K3 votes + S2 level": PI.zwf(S2), "K4 votes + S2 gap": PI.zwf(H.gap(S2, L))}

    full = np.array([d >= "2019" for d in dates])
    m22 = np.array(["2022" <= d < "2026" for d in dates])
    m26 = np.array([d >= "2026" for d in dates])
    post = np.array([d >= "2024" for d in dates])
    turns = np.array([d in TURNS for d in dates])
    win = np.array([d >= "2022" for d in dates])
    chg = np.concatenate([[False], y_cur[1:] != y_cur[:-1]])

    def acc(P, m):
        ok = m & ~np.isnan(P[:, 0])
        pred = np.array(PI.CLS)[np.argmax(np.nan_to_num(P, nan=-1), 1)]
        return f"{int((pred[ok] == y_cur[ok]).sum())}/{int(ok.sum())}"

    def row(name, P):
        print(f"{name:<30} {PI.logloss(P, y_cur, full):>7.3f} {PI.rps(P, y_cur, full):>6.3f} "
              f"{PI.logloss(P, y_cur, m22):>7.3f} {PI.logloss(P, y_cur, m26):>6.3f} "
              f"{PI.rps(P, y_cur, turns):>6.3f} {PI.rps(P, y_cur, post):>6.3f} "
              f"{acc(P, win):>6} {acc(P, win & chg):>5}   "
              + " ".join(f"{P[dates.index(t), PI.CLS.index(y_cur[dates.index(t)])]:.2f}" for t in TURNS))

    print(f"{'':<30} {'LL full':>7} {'RPS':>6} {'LL22-25':>7} {'LL26':>6} {'turns':>6} {'post':>6} "
          f"{'acc22+':>6} {'@chg':>5}   P(realized) at turns 22-03 24-09 25-09 26-09")
    menu = {"canonical (votes only)": b["P"]}
    row("canonical (votes only)", b["P"])
    for name, z in chans.items():
        P = H.fit_k(y, zlb, [F_vote, pad(sym(z))], start)[off:]
        menu[name] = P
        row(name, P)

    print("--- hindsight-free selection over {canonical, K1-K4} (rows above are diagnostics) ---")
    names = list(menu)
    idx = np.array([PI.CLS.index(v) for v in y_cur])
    ok = ~np.isnan(menu[names[0]][:, 0])
    ll = np.array([np.where(ok, -np.log(menu[n][np.arange(len(idx)), idx] + 1e-12), 0.0) for n in names])
    tot, cum = ll.sum(1), np.cumsum(ll, axis=1)
    for sel in ("WF", "LOO"):
        Pm, picks = np.full((len(idx), 3), np.nan), []
        for t in np.where(ok)[0]:
            k = int(np.argmin(cum[:, t - 1] if sel == "WF" else tot - ll[:, t]))
            Pm[t] = menu[names[k]][t]
            picks.append(names[k])
        row(f"{sel} selection", Pm)
        print("      picks: " + ", ".join(f"{n} x{picks.count(n)}"
                                          for n in sorted(set(picks), key=picks.count, reverse=True)))


if __name__ == "__main__":
    main()
