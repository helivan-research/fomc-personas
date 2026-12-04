"""EXPERIMENT 16 (menu and selection rule declared before scoring): how best to forecast from the
hawk-dove projection.

Signals (both are projections onto the fixed hawk-dove anchor axis; saved by experiment 15):
  S1  hawk-dove index: 15 stance questions, pure-relevance retrieval
  S2  timing projection: the ten next-meeting cut/hike answers, recency retrieval
Pre-meeting rate level L_t = target ceiling in effect the day before meeting t.

Feature menu (each walk-forward z-scored, entered as f = [-z, 0, +z]):
  M1  level            x_t
  M2  change           x_t - x_{t-1}
  M3  momentum         x_t - mean(x_{t-3..t-1})
  M4  gap to rate      residual of x_t from an OLS fit x ~ L on meetings before t
                       ("more hawkish than the current rate warrants")
  M5  lead-implied move  OLS L_{s+H} ~ x_s on pairs with s+H < t, H = 8 meetings (the lead found in
                       the paper); feature = predicted L_{t+H} - L_t
  M6  level + change   (two weights)
  M7  gap + change
  M8  lead move + change
Forecast: hazard prior over decision history since 2006 x exp(sum_k w_k f_k), zero-lower-bound
rule; weights re-fit walk-forward on past meetings (grid probability_index.LAMBDA_GRID).

Selection (revised before any further scoring, per the rule that a method's quality is measured
only without hindsight): every reported score must have its variant choice made without the scored
meeting. Two such selectors over the full menu (S1 x M1-M8, S2 x M1-M8; optionally + canonical):
  WF   walk-forward: at meeting t, the variant with lowest log-loss on its forecasts before t
  LOO  leave-one-out: at meeting t, the variant with lowest log-loss on all forecast meetings != t
Single-variant rows are diagnostics, not results: choosing among them by eye is hindsight.

Original selection: the menu is searched WALK-FORWARD -- at each meeting, the variant with the lowest
log-loss on its own earlier forecasts is used (META). META's score is the headline, because the
choice among variants is itself made on past data only. All variants are reported. H=8 was
chosen on the full sample in the AAAI paper; M5/M8 are flagged accordingly.

Run:  python paper/experiments/hawkdove_forecast.py
"""
import itertools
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

HIST = ROOT / "paper" / ".cache" / "history"
H = 8
MIN_FIT = 8
TURNS = ("2022-03-16", "2024-09-18", "2025-09-17", "2026-09-16")


def change(x):
    return np.concatenate([[0.0], np.diff(x)])


def gap(x, L):
    out = np.zeros(len(x))
    for t in range(len(x)):
        if t >= MIN_FIT and np.std(L[:t]) > 1e-9:
            b, a = np.polyfit(L[:t], x[:t], 1)
            out[t] = x[t] - (a + b * L[t])
    return out


def lead_move(x, L, h=H):
    out = np.zeros(len(x))
    for t in range(len(x)):
        s = np.arange(0, t - h)                      # pairs (s, s+h) with s+h < t: known at t
        if len(s) >= MIN_FIT and np.std(x[s]) > 1e-9:
            b, a = np.polyfit(x[s], L[s + h], 1)
            out[t] = (a + b * x[t]) - L[t]
    return out


def fit_k(y, zlb, Fs, start, grid=PI.LAMBDA_GRID):
    """Walk-forward hazard x exp(sum w_k F_k); weights by past log-likelihood (grid product)."""
    st = PI.streaks(y)
    pri = np.array([PI.hazard_prior(t, y, st) if t >= 1 else [np.nan] * 3 for t in range(len(y))])
    combos = list(itertools.product(grid, repeat=len(Fs)))
    idx = np.array([PI.CLS.index(v) for v in y])

    def probs(w):
        q = pri * np.exp(sum(wk * F for wk, F in zip(w, Fs)))
        q = q / q.sum(1, keepdims=True)
        q[zlb, 0] = 0.0
        return q / q.sum(1, keepdims=True)

    allP = [probs(w) for w in combos]
    ll = np.array([np.log(Pc[np.arange(len(y)), idx] + 1e-12) for Pc in allP])   # combos x n
    ll[:, 0] = 0.0
    cum = np.cumsum(ll, axis=1)
    P = np.full((len(y), 3), np.nan)
    for i in range(start, len(y)):
        P[i] = allP[int(np.argmax(cum[:, i - 1]))][i]
    return P


def main():
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = PI.build()
    dates, y_cur = b["dates"], b["y"]
    series = macro.load_fred()
    L = np.array([macro.macro_briefing(series, d)[0]["target_upper"] for d in dates], float)

    y, zlb, off = PI.history_context(y_cur, b["zlb"])
    start = off + PI.START
    pad = lambda f: np.concatenate([np.zeros((off, 3)), np.stack([-f, np.zeros(len(f)), f], 1)])
    full = np.array([d >= "2019" for d in dates])
    m22 = np.array(["2022" <= d < "2026" for d in dates])
    m26 = np.array([d >= "2026" for d in dates])
    post = np.array([d >= "2024" for d in dates])
    turns = np.array([d in TURNS for d in dates])

    def row(name, P):
        print(f"{name:<26} {PI.logloss(P, y_cur, full):>7.3f} {PI.rps(P, y_cur, full):>6.3f} "
              f"{PI.logloss(P, y_cur, m22):>7.3f} {PI.rps(P, y_cur, m22):>6.3f} "
              f"{PI.logloss(P, y_cur, m26):>6.3f} {PI.rps(P, y_cur, turns):>6.3f} "
              f"{PI.rps(P, y_cur, post):>6.3f}   "
              + " ".join(f"{P[dates.index(t), PI.CLS.index(y_cur[dates.index(t)])]:.2f}" for t in TURNS))

    print(f"{'':<26} {'LL full':>7} {'RPS':>6} {'LL22-25':>7} {'RPS':>6} {'LL26':>6} {'turns':>6} "
          f"{'post':>6}   P(realized) at turns 22-03 24-09 25-09 26-09")
    row("canonical (parsed votes)", b["P"])
    allP = {}
    for sig in ("S1", "S2"):
        x = np.load(HIST / f"exp15_{sig}.npy")
        feats = {"lvl": PI.zwf(x), "chg": PI.zwf(change(x)), "mom": PI.zwf(PI.mom(x)),
                 "gap": PI.zwf(gap(x, L)), "lead": PI.zwf(lead_move(x, L))}
        menu = {"M1 level": ["lvl"], "M2 change": ["chg"], "M3 momentum": ["mom"],
                "M4 gap to rate": ["gap"], "M5 lead move*": ["lead"], "M6 level+change": ["lvl", "chg"],
                "M7 gap+change": ["gap", "chg"], "M8 lead move+change*": ["lead", "chg"]}
        print(f"--- {sig} ---")
        Ps = {}
        for name, ks in menu.items():
            Ps[name] = fit_k(y, zlb, [pad(feats[k]) for k in ks], start)[off:]
            row(f"{sig} {name}", Ps[name])
            allP[f"{sig} {name}"] = Ps[name]
        # META: walk-forward choice among the menu by each variant's own past log-loss
        names = list(Ps)
        idx = np.array([PI.CLS.index(v) for v in y_cur])
        ll = np.array([[-np.log(Ps[n][t, idx[t]] + 1e-12) if not np.isnan(Ps[n][t, 0]) else 0.0
                        for t in range(len(y_cur))] for n in names])
        cum = np.cumsum(ll, axis=1)
        Pm = np.full_like(Ps[names[0]], np.nan)
        picks = []
        for t in range(len(y_cur)):
            if np.isnan(Ps[names[0]][t, 0]):
                continue
            k = int(np.argmin(cum[:, t - 1])) if t >= 1 else 0
            Pm[t] = Ps[names[k]][t]
            picks.append(names[k])
        row(f"{sig} META (walk-forward)", Pm)
        print(f"      META picks: " + ", ".join(f"{n}:{picks.count(n)}" for n in names if picks.count(n))
              + f"; last: {picks[-1]}")

    print("--- hindsight-free selection over the menu (diagnostic rows above are NOT results) ---")
    idx = np.array([PI.CLS.index(v) for v in y_cur])
    for label, menu_P in (("hawk-dove menu (16)", allP),
                          ("hawk-dove menu + parsed votes (17)", {**allP, "canonical": b["P"]})):
        names = list(menu_P)
        ok = ~np.isnan(menu_P[names[0]][:, 0])
        ll = np.array([np.where(ok, -np.log(menu_P[n][np.arange(len(idx)), idx] + 1e-12), 0.0)
                       for n in names])
        tot, cum = ll.sum(1), np.cumsum(ll, axis=1)
        for sel in ("WF", "LOO"):
            Pm, picks = np.full((len(idx), 3), np.nan), []
            for t in np.where(ok)[0]:
                crit = cum[:, t - 1] if sel == "WF" else tot - ll[:, t]
                k = int(np.argmin(crit))
                Pm[t] = menu_P[names[k]][t]
                picks.append(names[k])
            row(f"{sel}: {label}"[:26], Pm)
            top = sorted(set(picks), key=picks.count, reverse=True)[:3]
            print("      picks: " + ", ".join(f"{n} x{picks.count(n)}" for n in top))


if __name__ == "__main__":
    main()
