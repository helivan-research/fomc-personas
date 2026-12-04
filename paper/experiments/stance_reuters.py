"""EXPERIMENT 29 (design declared before scoring): stance recovery against a dated, citable external
ground truth -- Reuters' "Fed hawks and doves" grids (data/reuters_hawk_dove.json; four versions,
2025-06-25 .. 2026-04-21) -- replacing the undocumented hand-written reputational ordering.

For each Reuters version dated T:
  members   those rated by Reuters on T, with a persona in our corpus, and in office on T
  corpus    each member's statements public strictly before T (fig_index._public_asof: embargoed
            transcripts dated at release)
  estimates projected onto the fixed hawk-dove anchor axis, as paper/fig_stance.py:
              persona-based   mean embedding of the persona's answers to the 30 curated questions, k=3,
                              retrieval z(relevance) + persona.BETA z(recency), ages from T,
                              pooled over N_RUNS generation runs
              corpus average  mean embedding of the member's statements before T
              retrieval-based mean embedding of the top-3 statements retrieved per question
  score     Kendall's tau-b between the projection and the Reuters category (Dove=0 .. Hawk=4; ties)
Also: agreement between consecutive Reuters versions on their common members -- how stable the ground
truth itself is. Headline: the mean tau over the four versions, per estimate.
Personas keep their current biographies (system prompts); every retrievable statement predates T.

Run:  python paper/experiments/stance_reuters.py      (~$3 of generation the first time; cached)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parent.parent.parent
for p in (ROOT, ROOT / "paper", ROOT / "paper" / "experiments"):
    sys.path.insert(0, str(p))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import fomc_personas as fp                 # noqa: E402
from fomc_personas import roles            # noqa: E402
import fig_index as F                      # noqa: E402

CACHE = ROOT / "paper" / ".cache" / "stance_reuters"
CACHE.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "paper" / ".cache" / "history" / "exp29_stance_reuters.json"
N_RUNS, K = 5, 3


def resp_path(T, k, r):
    """Answers at retrieval recency weight persona.BETA (k = 0 retrieves nothing, so beta is moot)."""
    from fomc_personas.persona import BETA
    return CACHE / (f"resp_{T}_k{k}_r{r}.json" if k == 0 else f"resp_{T}_k{k}_b{BETA}_r{r}.json")


def load_reuters():
    return json.loads((ROOT / "data" / "reuters_hawk_dove.json").read_text())


def main():
    rt = load_reuters()
    scale = {c: i for i, c in enumerate(rt["scale"])}
    df = fp.load_chunks(embeddings="cached")
    bios = fp.load_bios()
    u = fp.axis(fp.load_anchors())
    queries = fp.load_queries("curated")
    report, labels_by_date = {"snapshots": {}}, {}
    print(f"{'Reuters version':<16} {'n':>3} {'persona':>8} {'corpus':>7} {'retrieval':>9}   per-run persona tau")
    for snap in rt["snapshots"]:
        T = snap["date"]
        df_t = F._public_asof(df, T)
        members = sorted(m for m in snap["labels"]
                         if m in set(df_t["member"]) and roles.office_at(m, T) is not None)
        y = [scale[snap["labels"][m]] for m in members]
        labels_by_date[T] = {m: scale[snap["labels"][m]] for m in members}

        def tau(rep):
            s = fp.project(rep, u)
            return float(kendalltau([s[m] for m in members], y).correlation)

        runs = []
        for r in range(N_RUNS):
            p = resp_path(T, K, r)
            if not p.exists():
                p.write_text(json.dumps(fp.respond(df_t, members, queries, bios, k=K, asof=T)))
            runs.append(json.loads(p.read_text()))
        reps = [fp.meanpool_generated(rr) for rr in runs]
        persona = {m: np.mean([rep[m] for rep in reps], axis=0) for m in members}
        corpus = {m: v for m, v in fp.meanpool_corpus(df_t).items() if m in members}
        retrieved = {m: v for m, v in fp.meanpool_retrieved(df_t[df_t["member"].isin(members)], queries, K, asof=T).items()}
        row = {"n": len(members), "persona": tau(persona), "corpus": tau(corpus), "retrieval": tau(retrieved),
               "persona_runs": [tau(rep) for rep in reps], "members": members}
        report["snapshots"][T] = row
        print(f"{T:<16} {row['n']:>3} {row['persona']:>8.2f} {row['corpus']:>7.2f} {row['retrieval']:>9.2f}   "
              + " ".join(f"{t:.2f}" for t in row["persona_runs"]), flush=True)

    snaps = list(report["snapshots"].values())
    report["mean"] = {k: float(np.mean([s[k] for s in snaps])) for k in ("persona", "corpus", "retrieval")}
    print(f"{'mean':<16} {'':>3} {report['mean']['persona']:>8.2f} {report['mean']['corpus']:>7.2f} "
          f"{report['mean']['retrieval']:>9.2f}")
    dates = list(labels_by_date)
    agree = {}
    for a, b in zip(dates, dates[1:]):
        common = sorted(set(labels_by_date[a]) & set(labels_by_date[b]))
        agree[f"{a} vs {b}"] = float(kendalltau([labels_by_date[a][m] for m in common],
                                                [labels_by_date[b][m] for m in common]).correlation)
    report["reuters_agreement"] = agree
    print("Reuters versions agree with each other (tau-b on common members):",
          ", ".join(f"{k}: {v:.2f}" for k, v in agree.items()))
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
