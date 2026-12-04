"""Figure 3 -- stance recovery against Reuters' dated hawk-dove grids (experiment 29).

Ground truth: Reuters' recurring "Fed hawks and doves" feature (data/reuters_hawk_dove.json), four dated
versions placing each official Dove < Dovish < Centrist < Hawkish < Hawk. Every panel weighs the four
versions equally; for a version dated T every estimate uses only statements public before T.

  (a-c) one point per member: Reuters category (horizontal, hawk to dove) against the member's rank
        under one estimate (scaled to [0, 1] within each version), both averaged over the versions in
        which the member is rated, at k=3: (a) corpus average, (b) retrieval-based, (c) persona-based;
        tau between the two averages; line: least-squares fit
  (d)   Kendall's tau-b vs retrieval depth k, between mean Reuters rank and mean estimated rank as in
        (a-c) (k=0: biography alone; the corpus average has no retrieval); band: sd over generation runs
  (e)   persona tau vs the number of questions (random subsets of the 30, the same subset at every
        version), tau as in (a-c)
  (f)   tau at each Reuters version for the three estimates (colors as in (d))

Persona answers at k=3 come from paper/experiments/stance_reuters.py (run first, from here); this script
adds the other depths k for every version. All generation is cached.

Run:  python paper/fig_stance.py          (writes paper/figures/fig_stance.pdf)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.random import default_rng
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "paper", ROOT / "paper" / "experiments"):
    sys.path.insert(0, str(p))

import fomc_personas as fp                 # noqa: E402
import fig_index as F                      # noqa: E402
import stance_reuters as SR                # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3})
KS = range(6)
SUBSETS = (1, 2, 3, 5, 8, 12, 16, 20, 25)


def main():
    SR.main()                                       # k=3 answers and per-version taus (cached)
    res = json.loads(SR.OUT.read_text())
    rt = SR.load_reuters()
    scale = {c: i for i, c in enumerate(rt["scale"])}
    df = fp.load_chunks(embeddings="cached")
    bios = fp.load_bios()
    u = fp.axis(fp.load_anchors())
    queries = fp.load_queries("curated")
    nq = len(queries)
    rng = default_rng(0)

    # scores[key][T] = {member: hawk-dove position}; key names an estimate (and depth / run / subset)
    scores, cats = {}, {}
    for snap in rt["snapshots"]:
        T = snap["date"]
        df_t = F._public_asof(df, T)
        members = res["snapshots"][T]["members"]
        cats[T] = {m: scale[snap["labels"][m]] for m in members}
        sub = df_t[df_t["member"].isin(members)]

        def runs(k):
            out = []
            for r in range(SR.N_RUNS):
                p = SR.resp_path(T, k, r)
                if not p.exists():
                    print(f"  generating persona answers ({T}, k={k}, run {r}) ...", flush=True)
                    p.write_text(json.dumps(fp.respond(df_t, members, queries, bios, k=k, asof=T)))
                out.append(json.loads(p.read_text()))
            return out

        scores.setdefault("corpus", {})[T] = fp.project(fp.meanpool_corpus(sub), u)
        for k in KS:
            per_run = [{m: fp.embed([a or " " for a in r[m]]) @ u for m in members} for r in runs(k)]
            proj = {m: np.mean([pr[m] for pr in per_run], axis=0) for m in members}
            scores.setdefault(("persona", k), {})[T] = {m: float(proj[m].mean()) for m in members}
            for r, pr in enumerate(per_run):
                scores.setdefault(("persona", k, r), {})[T] = {m: float(pr[m].mean()) for m in members}
            scores.setdefault(("retrieval", k), {})[T] = (
                {m: float(fp.embed([bios[m]])[0] @ u) for m in members} if k == 0
                else fp.project(fp.meanpool_retrieved(sub, queries, k, asof=T), u))
            if k == 3:
                for s_ in SUBSETS:
                    for d in range(40):
                        q = default_rng(1000 * s_ + d).choice(nq, s_, replace=False)   # same draw at every version
                        scores.setdefault(("subset", s_, d), {})[T] = {m: float(proj[m][q].mean()) for m in members}

    def mean_ranks(by_T):
        """Per member: Reuters category and rank under the estimate (scaled to [0, 1] within each
        version; 0 = most hawkish), each averaged over the versions in which the member is rated."""
        acc = {}
        for T, sc in by_T.items():
            order = sorted(sc, key=lambda m: -sc[m])
            for i, m in enumerate(order):
                acc.setdefault(m, []).append((4 - cats[T][m], i / (len(order) - 1)))
        mem = sorted(acc)
        return (mem, np.array([np.mean([v[0] for v in acc[m]]) for m in mem]),
                np.array([np.mean([v[1] for v in acc[m]]) for m in mem]))

    def tau(by_T):
        _, hx, rk = mean_ranks(by_T)
        return float(kendalltau(hx, rk).correlation)

    per_tau = [tau(scores[("persona", k)]) for k in KS]
    per_sd = [float(np.std([tau(scores[("persona", k, r)]) for r in range(SR.N_RUNS)])) for k in KS]
    ret_tau = [tau(scores[("retrieval", k)]) for k in KS]
    corpus_tau = tau(scores["corpus"])
    q = {s_: (float(np.mean(v)), float(np.std(v)))
         for s_, v in ((s_, [tau(scores[("subset", s_, d)]) for d in range(40)]) for s_ in SUBSETS)}
    rankrank = []
    for name, key in (("corpus average", "corpus"), ("retrieval-based", ("retrieval", 3)),
                      ("persona-based", ("persona", 3))):
        mem, hx, rk = mean_ranks(scores[key])
        kt = kendalltau(hx, rk)
        rankrank.append((name, mem, hx, rk, float(kt.correlation), float(kt.pvalue)))
    summary = {"definition": "tau between mean Reuters rank and mean estimated rank over the versions",
               "per_tau": per_tau, "per_sd": per_sd, "ret_tau": ret_tau, "corpus_tau": corpus_tau, "qcount": q,
               "per_version_mean": res["mean"]}
    SR.OUT.with_name("fig_stance_mean.json").write_text(json.dumps(summary, indent=1))
    _plot(rankrank, list(KS), corpus_tau, ret_tau, per_tau, per_sd, q, nq, res)
    print("top row:", ", ".join(f"{r[0]} tau={r[4]:.2f} p={r[5]:.3f} n={len(r[1])}" for r in rankrank))
    print(f"wrote {FIG / 'fig_stance.pdf'}  (mean-rank tau: persona by k "
          + " ".join(f"{t:.2f}" for t in per_tau) + "; retrieval by k "
          + " ".join(f"{t:.2f}" for t in ret_tau) + f"; corpus {corpus_tau:.2f})")


def _plot(rankrank, ks, corpus_tau, ret_tau, per_tau, per_sd, qcount, nq, res):
    blue, orange, grey = "#4C72B0", "#DD8452", "0.55"
    fig = plt.figure(figsize=(7.2, 3.4))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.34, height_ratios=[1.3, 1])
    for j, (name, mem, hx, rk, t, pv) in enumerate(rankrank):
        a = fig.add_subplot(gs[0, j])
        a.scatter(hx, rk, c=hx, cmap="coolwarm_r", vmin=0, vmax=4, s=22, edgecolor="k", lw=.25, zorder=2)
        slope, icpt = np.polyfit(hx, rk, 1)
        a.plot([0, 4], [icpt, icpt + 4 * slope], color="k", lw=0.9, zorder=3)
        a.set_title(f"({chr(97 + j)}) {name}", fontsize=7, pad=2)
        ptxt = next((f"p<{c:g}" for c in (0.001, 0.01, 0.05) if pv < c), f"p={pv:.2f}")
        a.text(0.05, 0.95, f"$\\tau={t:1.2f}$ ({ptxt})", transform=a.transAxes, fontsize=6, va="top")
        a.set_xticks(range(5)); a.set_xticklabels(["H", "Hk", "C", "Dv", "D"], fontsize=5.5)
        a.set_yticks([0, 1]); a.set_xlabel("Mean Reuters rank", fontsize=6.5, labelpad=1)
        a.tick_params(length=2, pad=1.5); a.set_xlim(-0.6, 4.6); a.set_ylim(-0.05, 1.05)
        if j == 0:
            a.set_yticklabels(["hawk", "dove"], fontsize=5.5); a.set_ylabel("Mean estimated rank", fontsize=6.5, labelpad=1)
        else:
            a.set_yticklabels([])

    ad = fig.add_subplot(gs[1, 0])
    ad.axhline(corpus_tau, ls="--", color=grey, lw=1.0, label="corpus average")
    ad.plot(ks, ret_tau, "-o", color=orange, ms=3, lw=1.1, label="retrieval-based")
    ad.plot(ks, per_tau, "-o", color=blue, ms=3, lw=1.1, label="persona-based")
    pt, sd = np.array(per_tau), np.array(per_sd)
    ad.fill_between(ks, pt - sd, pt + sd, color=blue, alpha=0.15, lw=0)
    ad.set_xlabel("retrieval depth $k$", fontsize=7); ad.set_ylabel(r"Kendall $\tau$", fontsize=7)
    ad.set_title("(d) recovery vs. retrieval depth", fontsize=7); ad.set_ylim(-0.2, 0.75)
    ad.tick_params(labelsize=6); ad.legend(fontsize=5, frameon=False, loc="upper left")

    ae = fig.add_subplot(gs[1, 1])
    xs = sorted(qcount)
    mean = np.array([qcount[s][0] for s in xs]); sd = np.array([qcount[s][1] for s in xs])
    ae.fill_between(xs, mean - sd, mean + sd, color=blue, alpha=0.15)
    ae.plot(xs, mean, "-o", color=blue, ms=3, lw=1.1, label="random subsets")
    ae.scatter([nq], [per_tau[3]], marker="*", s=70, color=blue, zorder=5, edgecolor="k", lw=.3)
    ae.text(nq, per_tau[3] - 0.07, "full set", fontsize=5.5, va="top", ha="center", color=blue)
    ae.set_xlabel("number of queries", fontsize=7); ae.set_ylabel(r"Kendall $\tau$", fontsize=7)
    ae.set_title("(e) recovery vs. query-set size", fontsize=7); ae.set_ylim(-0.2, 0.75); ae.set_xlim(0, nq + 1)
    ae.tick_params(labelsize=6); ae.legend(fontsize=5, frameon=False, loc="upper left")

    af = fig.add_subplot(gs[1, 2])
    dates = list(res["snapshots"])
    x = np.arange(len(dates))
    af.axhline(0, color="k", lw=0.5)
    for key, col, lab, ls in (("persona", blue, "persona-based", "-"), ("retrieval", orange, "retrieval-based", "-"),
                              ("corpus", grey, "corpus average", "--")):
        af.plot(x, [res["snapshots"][d][key] for d in dates], ls, marker="o", color=col, ms=3, lw=1.1, label=lab)
    af.set_xticks(x); af.set_xticklabels([f"{d[2:4]}/{d[5:7]}" for d in dates], fontsize=6)
    af.set_xlabel("Reuters version", fontsize=7); af.set_ylabel(r"Kendall $\tau$", fontsize=7)
    af.set_title("(f) recovery over time", fontsize=7); af.set_ylim(-0.2, 0.75)
    af.tick_params(labelsize=6)

    from matplotlib.ticker import FormatStrFormatter
    for a in (ad, ae, af):                          # bottom row: shared y-axis, ticks 0..0.6 by 0.2
        a.set_yticks(np.arange(0, 0.61, 0.2))
        a.yaxis.set_major_formatter(FormatStrFormatter("%1.1f"))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "fig_stance.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
