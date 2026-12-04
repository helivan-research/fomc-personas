"""EXPERIMENT 31 (robustness check, declared before scoring; NOT a selection criterion -- beta is chosen by
leak-free walk-forward cross-validation on the forecast, experiment 32): how does stance recovery against
the Reuters grids vary with the retrieval recency weight beta?

Same protocol as experiment 29 / paper/fig_stance.py (four Reuters versions, corpus cut at each version
date, the 30 curated questions, k = 3, fixed hawk-dove axis), except retrieval ranks the member's
statements by z(relevance) + beta * z(exp(-age / 2 yr)), ages measured from the version date
(beta = inf: recency only). beta = 0 is exactly experiment 29's relevance-only retrieval, so its runs
are reused. Three generation runs per beta.

Reported per beta: the Figure 3 headline (tau between mean Reuters rank and mean estimated rank over
versions, runs pooled) with its p-value, the per-run spread, the per-version mean tau, and the same for
the retrieval-based (no generation) estimate.

Run:  python paper/experiments/beta_stance.py      (~25k generations, ~$2; cached)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parent.parent.parent
for p in (ROOT, ROOT / "paper", ROOT / "paper" / "experiments"):
    sys.path.insert(0, str(p))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import fomc_personas as fp                                  # noqa: E402
from fomc_personas import roles                             # noqa: E402
from fomc_personas.persona import system_prompt, generate, _user_prompt   # noqa: E402
import fig_index as F                                       # noqa: E402
import stance_reuters as SR                                 # noqa: E402

CACHE = ROOT / "paper" / ".cache" / "beta_stance"
CACHE.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "paper" / ".cache" / "history" / "exp31_beta_stance.json"
BETAS = (0.0, 0.15, 0.45, 1.5, float("inf"))
K, TAU, N_RUNS = 3, 2.0, 3


def _z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else x * 0.0


def _top(emb, ages, q, beta):
    rec = np.exp(-np.maximum(ages, 0.0) / TAU)
    score = rec if np.isinf(beta) else _z(emb @ q) + beta * _z(rec)
    return np.argsort(-score)[:K]


def respond(df_t, members, queries, qv, bios, T, beta, run):
    if beta == 0.0:
        p = SR.CACHE / f"resp_{T}_k{K}_r{run}.json"         # experiment 29 (relevance only)
    else:
        p = CACHE / f"resp_{T}_b{beta}_r{run}.json"
    if p.exists():
        return json.loads(p.read_text())
    metas, messages = [], []
    for m in members:
        g = df_t[df_t["member"] == m]
        emb, text = np.vstack(g["embedding"].values), g["text"].values
        ages = (pd.Timestamp(T) - pd.to_datetime(g["postedAt"], errors="coerce")).dt.days.values / 365.25
        ages = np.nan_to_num(ages, nan=99.0)
        sysp = system_prompt(m, bios.get(m, ""))
        for qi, q in enumerate(queries):
            retrieved = [text[i] for i in _top(emb, ages, qv[qi], beta)]
            metas.append((m, qi))
            messages.append([{"role": "system", "content": sysp},
                             {"role": "user", "content": _user_prompt(q, retrieved)}])
    comps = generate(messages)
    out = {m: [""] * len(queries) for m in members}
    for (m, qi), c in zip(metas, comps):
        out[m][qi] = c
    p.write_text(json.dumps(out))
    return out


def retrieved_pool(df_t, members, qv, T, beta):
    out = {}
    for m in members:
        g = df_t[df_t["member"] == m]
        emb = np.vstack(g["embedding"].values)
        ages = (pd.Timestamp(T) - pd.to_datetime(g["postedAt"], errors="coerce")).dt.days.values / 365.25
        ages = np.nan_to_num(ages, nan=99.0)
        out[m] = np.mean([emb[_top(emb, ages, qv[i], beta)].mean(0) for i in range(len(qv))], axis=0)
    return out


def mean_rank_tau(by_T, cats):
    """As paper/fig_stance.py: per member, Reuters category and within-version rank, averaged over versions."""
    acc = {}
    for T, sc in by_T.items():
        order = sorted(sc, key=lambda m: -sc[m])
        for i, m in enumerate(order):
            acc.setdefault(m, []).append((4 - cats[T][m], i / (len(order) - 1)))
    mem = sorted(acc)
    kt = kendalltau([np.mean([v[0] for v in acc[m]]) for m in mem], [np.mean([v[1] for v in acc[m]]) for m in mem])
    return float(kt.correlation), float(kt.pvalue)


def main():
    rt = SR.load_reuters()
    scale = {c: i for i, c in enumerate(rt["scale"])}
    df = fp.load_chunks(embeddings="cached")
    bios = fp.load_bios()
    u = fp.axis(fp.load_anchors())
    queries = fp.load_queries("curated")
    qv = fp.embed(list(queries))
    snaps = []
    for snap in rt["snapshots"]:
        T = snap["date"]
        df_t = F._public_asof(df, T)
        members = sorted(m for m in snap["labels"]
                         if m in set(df_t["member"]) and roles.office_at(m, T) is not None)
        snaps.append((T, df_t, members, {m: scale[snap["labels"][m]] for m in members}))
    cats = {T: c for T, _, _, c in snaps}

    report = {"betas": {}}
    print(f"{'beta':>6} {'persona tau (p)':>17} {'per-run':>18} {'per-ver':>8}  {'retrieval tau (p)':>18} {'per-ver':>8}")
    for beta in BETAS:
        pooled, runs, ret, pv_p, pv_r = {}, [{} for _ in range(N_RUNS)], {}, [], []
        for T, df_t, members, c in snaps:
            reps = [fp.meanpool_generated(respond(df_t, members, queries, qv, bios, T, beta, r))
                    for r in range(N_RUNS)]
            for r, rep in enumerate(reps):
                runs[r][T] = fp.project(rep, u)
            pooled[T] = fp.project({m: np.mean([rep[m] for rep in reps], axis=0) for m in members}, u)
            ret[T] = fp.project(retrieved_pool(df_t, members, qv, T, beta), u)
            y = [c[m] for m in members]
            pv_p.append(kendalltau([pooled[T][m] for m in members], y).correlation)
            pv_r.append(kendalltau([ret[T][m] for m in members], y).correlation)
        tp, pp = mean_rank_tau(pooled, cats)
        tr, pr = mean_rank_tau(ret, cats)
        row = {"persona_tau": tp, "persona_p": pp, "persona_runs": [mean_rank_tau(r, cats)[0] for r in runs],
               "persona_per_version_mean": float(np.mean(pv_p)), "retrieval_tau": tr, "retrieval_p": pr,
               "retrieval_per_version_mean": float(np.mean(pv_r))}
        report["betas"][str(beta)] = row
        print(f"{beta:>6} {tp:>9.2f} ({pp:.2f}) {' '.join(f'{x:.2f}' for x in row['persona_runs']):>18} "
              f"{row['persona_per_version_mean']:>8.2f}  {tr:>10.2f} ({pr:.2f}) {row['retrieval_per_version_mean']:>8.2f}",
              flush=True)
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
