"""Figure: which questions to ask, and how many (paper Section 6; experiments 21-22 on the published model).

  (a) forecast quality from ONE question at a time (full-record log-loss; lower is better): the vote
      reading of each original cut/hike pair, each new pair, and each neutral question; and the
      hawk-dove reading of each stance question and each neutral question
  (b) the published forecast (average of both readings) on random k-subsets of the 25 neutral
      questions: mean and 10th-90th percentile band
Every forecast is the published machinery (paper/experiments/final_forecast.py): member-debiased vote
shares / gap-to-rate hawk-dove projection, run-length hazard prior, lambda fit exactly walk-forward.

Run:  python paper/fig_questions.py          (writes paper/figures/fig_questions.pdf; ~20 min)
      python paper/fig_questions.py --replot (redraw from paper/.cache/history/fig_questions.json)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "paper", ROOT / "paper" / "experiments"):
    sys.path.insert(0, str(p))

import fomc_personas as fp                 # noqa: E402
from fomc_personas import macro            # noqa: E402
import probability_index as PI            # noqa: E402
import hawkdove_forecast as H              # noqa: E402
import question_pool as Q                  # noqa: E402
import final_forecast as FF                # noqa: E402
import simplify as S                       # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
OUT = PI.HIST / "fig_questions.json"
BETA0 = Q.BETA0                            # the site index's 15 stance answers (beta 1.5)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3})
RED, BLUE, GREY = "#C44E52", "#4C72B0", "#8a8f98"
KS = (1, 2, 3, 5, 8, 12, 18, 25)
N_SUB = 20
RNG = np.random.default_rng(0)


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
    u = fp.axis(fp.load_anchors())
    ll = lambda P: PI.logloss(P, y, full)
    fit = lambda f: S.forecast_exact(y, f, zlb)[0]

    # per (meeting, member, question) vote labels and projections
    items = Q.load_vote_items(dates)                     # pairs and neutral: (hike vote, cut vote)

    def vote_P(names):
        sha, sca = S.anomalies(Q.support(items, names, dates), dates, defaults=False)
        return fit(np.stack([sca, zero, sha], 1))

    def neutral_support(qs):
        out = {}
        for d in dates:
            out[d] = {}
            for m in items["NEUT0"][d]:
                lab = []
                for q in qs:
                    h, c = items[f"NEUT{q}"][d].get(m, (np.nan, np.nan))
                    if h == 1 and c != 1:
                        lab.append(1)
                    elif c == 1 and h != 1:
                        lab.append(-1)
                    elif h == 0 and c == 0:
                        lab.append(0)
                if lab:
                    lab = np.array(lab)
                    out[d][m] = (float(np.mean(lab == 1)), float(np.mean(lab == -1)))
        return out

    def proj_cube(cdir, n):
        cube = np.full((len(dates), n), np.nan)
        for i, d in enumerate(dates):
            rows = []
            for rs in json.loads((cdir / f"resp_{d}.json").read_text()).values():
                v = np.full(n, np.nan)
                ok = [j for j, r in enumerate(rs[:n]) if r]
                if ok:
                    v[ok] = fp.embed([rs[j] for j in ok]) @ u
                rows.append(v)
            cube[i] = np.nanmean(np.vstack(rows), axis=0)
        return cube

    def hd_P(x):
        z = PI.zwf(H.gap(x, L))
        return fit(np.stack([-z, zero, z], 1))

    neut_cube = proj_cube(FF.RESP, len(Q.NEUTRAL))
    stance_cube = np.hstack([proj_cube(BETA0, 15), proj_cube(Q.POOL / f"stance_new_b{Q.B}", len(Q.NEW_STANCE))])

    if "--replot" in sys.argv and OUT.exists():
        saved = json.loads(OUT.read_text())
        return plot(saved["single"], {int(k): v for k, v in saved["curve"].items()}, ll(b["P"]))
    print("single questions ...", flush=True)
    single = {
        "vote: original pairs": [ll(vote_P([f"ORIG{i}"])) for i in range(5)],
        "vote: new pairs": [ll(vote_P([f"NEW{i}"])) for i in range(len(Q.NEW_PAIRS))],
        "vote: neutral": [ll(fit(np.stack([S.anomalies(neutral_support([q]), dates, False)[1], zero,
                                           S.anomalies(neutral_support([q]), dates, False)[0]], 1)))
                          for q in range(len(Q.NEUTRAL))],
        "hawk-dove: stance": [ll(hd_P(stance_cube[:, j])) for j in range(stance_cube.shape[1])],
        "hawk-dove: neutral": [ll(hd_P(neut_cube[:, j])) for j in range(neut_cube.shape[1])],
    }
    for k, v in single.items():
        print(f"  {k:<22} median {np.median(v):.3f}  range {min(v):.3f}-{max(v):.3f}", flush=True)

    print("k-subsets of the neutral questions ...", flush=True)
    curve = {}
    for k in KS:
        subs = [list(range(len(Q.NEUTRAL)))] if k == len(Q.NEUTRAL) else \
            [sorted(RNG.choice(len(Q.NEUTRAL), k, replace=False).tolist()) for _ in range(N_SUB)]
        vals = []
        for qs in subs:
            sha, sca = S.anomalies(neutral_support(qs), dates, defaults=False)
            P = (fit(np.stack([sca, zero, sha], 1)) + hd_P(np.nanmean(neut_cube[:, qs], axis=1))) / 2
            vals.append(ll(P))
        curve[k] = {"mean": float(np.mean(vals)), "p10": float(np.percentile(vals, 10)),
                    "p90": float(np.percentile(vals, 90))}
        print(f"  k={k:>2}  {curve[k]['mean']:.3f}  ({curve[k]['p10']:.3f}-{curve[k]['p90']:.3f})", flush=True)
    OUT.write_text(json.dumps({"single": single, "curve": curve}, indent=1))
    plot(single, curve, ll(b["P"]))


def plot(single, curve, published):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.3})
    ax = axs[0]
    names = list(single)
    for i, n in enumerate(names):
        v = np.array(single[n])
        col = BLUE if n.startswith("vote") else RED
        ax.scatter(v, np.full(len(v), i) + RNG.uniform(-0.15, 0.15, len(v)), s=8, color=col, alpha=0.7, lw=0)
        ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color="k", lw=1.2)
    ax.axvline(published, color=GREY, ls="--", lw=0.9)
    ax.text(published, len(names) - 0.45, " published", fontsize=6.5, color=GREY, va="bottom")
    XMAX = 0.72                                          # a few stance questions lie far right
    for i, n in enumerate(names):
        far = int(np.sum(np.array(single[n]) > XMAX))
        if far:
            ax.annotate(f"{far} more $\\rightarrow$", (XMAX, i), xytext=(-2, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=6.5, color=GREY)
    ax.set_xlim(0.38, XMAX)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n} ({len(single[n])})" for n in names], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("log-loss from a single question (lower is better)")
    ax.set_title("(a) one question at a time", fontsize=8)

    ax = axs[1]
    ks = list(curve)
    ax.fill_between(ks, [curve[k]["p10"] for k in ks], [curve[k]["p90"] for k in ks], color=BLUE, alpha=0.2, lw=0)
    ax.plot(ks, [curve[k]["mean"] for k in ks], color=BLUE, marker="o", ms=2.5, lw=1.2)
    ax.set_xlabel("number of neutral questions $k$")
    ax.set_ylabel("log-loss")
    ax.set_title("(b) how many questions", fontsize=8)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "fig_questions.pdf", bbox_inches="tight")
    print(f"wrote {FIG / 'fig_questions.pdf'}")


if __name__ == "__main__":
    main()
