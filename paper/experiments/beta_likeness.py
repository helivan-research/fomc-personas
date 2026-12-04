"""EXPERIMENT 30 (design declared before any completion is scored): choose the retrieval recency weight
beta by LIKENESS, so that no rate outcome and no Reuters grid touches the choice.

Retrieval score (retrieval_cv.retrieve_weighted): z(relevance) + beta * z(exp(-age / 2 yr)). The grid
comes from the no-generation diagnostic of 2026-12-04: points where the top-3 overlap with
relevance-only retrieval steps down evenly (100 / 75 / 50 / 25 / ~0 %):
    BETAS = 0, 0.15, 0.45, 1.5, inf     (inf: recency only -- the member's newest statements)

Detectability (fomc_personas.likeness), made POINT-IN-TIME so recency means something: each held-out
statement (the fixed seed-0 split of paper/fig_likeness.py, members with >= 80 chunks) is completed by
the persona retrieving only from the member's statements publicly available strictly before that
statement's date (embargoed transcripts dated at release), ages measured from that date; k = 3;
statements with fewer than MIN_POOL earlier statements are dropped (the same set for every beta).
Three generation runs per beta.

Criterion (declared): the beta with the LOWEST median per-member detectability tau (averaged over runs)
is chosen and then used throughout -- likeness, stance, the hawk-dove index, and the forecast. Reported:
median and mean tau per beta, per-run medians, and the real-real floor.

Run:  python paper/experiments/beta_likeness.py      (~11k generations, ~$3; cached)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
for p in (ROOT, ROOT / "paper", ROOT / "paper" / "experiments"):
    sys.path.insert(0, str(p))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import fomc_personas as fp                         # noqa: E402
from fomc_personas import likeness as LK           # noqa: E402
from fomc_personas.persona import system_prompt, generate   # noqa: E402

CACHE = ROOT / "paper" / ".cache" / "beta_likeness"
CACHE.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "paper" / ".cache" / "history" / "exp30_beta_likeness.json"
BETAS = (0.0, 0.15, 0.45, 1.5, float("inf"))
K, TAU, N_RUNS, MIN_CHUNKS, MIN_POOL = 3, 2.0, 3, 80, 10


def _avail(df):
    ts = pd.to_datetime(df["postedAt"], errors="coerce").astype("datetime64[ns]")
    av = ts.copy()
    tr = (df["source"] == "fomc_transcript").values
    av[tr] = pd.to_datetime((ts[tr].dt.year + 6).astype(str) + "-01-15").astype("datetime64[ns]")
    return ts, av


def _z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else x * 0.0


def complete(pool, test, bios, beta, run):
    p = CACHE / f"completions_b{beta}_r{run}.json"
    if p.exists():
        return json.loads(p.read_text())
    metas, messages = [], []
    for name in sorted(test):
        sysp = system_prompt(name, bios.get(name, ""))
        g = pool[name]
        ts, av = _avail(g)
        emb, text = np.vstack(g["embedding"].values), g["text"].values
        t_ts = pd.to_datetime(test[name]["postedAt"], errors="coerce")
        for j in range(len(test[name])):
            D = t_ts.iloc[j]
            if pd.isna(D):
                continue
            ok = (av < D).values
            if ok.sum() < MIN_POOL:
                continue
            quote = test[name].iloc[j]["quote"]
            seed = LK._seed_of(quote)
            nrem = max(1, len(str(quote).split()) - len(str(seed).split()))
            rec = np.exp(-np.maximum((D - ts[ok]).dt.days.values / 365.25, 0) / TAU)
            if np.isinf(beta):
                score = rec
            else:
                score = _z(emb[ok] @ fp.embed([seed])[0]) + beta * _z(rec)
            top = np.argsort(-score)[:K]
            retrieved = "\n".join(f"- {text[ok][int(i)]}" for i in top)
            user = (f"Here are statements/positions you have actually expressed:\n{retrieved}\n\n"
                    f"Continue the following statement in your own voice, expressing the views you "
                    f"actually hold. Write approximately {nrem} more words, matching the brevity and "
                    f"register of the examples; do not use emojis.\n\nStatement to continue: \"{seed}\"")
            metas.append({"governor": name, "seed": seed, "real_quote": quote})
            messages.append([{"role": "system", "content": sysp}, {"role": "user", "content": user}])
    comps = generate(messages, max_tokens=120)
    out = [{**m, "completion": c} for m, c in zip(metas, comps) if c]
    p.write_text(json.dumps(out))
    return out


def main():
    df = fp.load_chunks(embeddings="cached")
    counts = df["member"].value_counts()
    df = df[df["member"].isin(counts[counts >= MIN_CHUNKS].index)].reset_index(drop=True)
    bios = fp.load_bios()
    pool, test = LK.split(df)
    report = {"betas": {}}
    print(f"{'beta':>6} {'median tau_det':>15} {'mean':>6}   per-run medians        n members")
    floor = None
    for beta in BETAS:
        runs = [LK.detect_taus(complete(pool, test, bios, beta, r), with_floor=(r == 0)) for r in range(N_RUNS)]
        if floor is None:
            floor = float(np.median(list(runs[0][1].values())))
        per = [r[0] if isinstance(r, tuple) else r for r in runs]
        members = sorted(set.intersection(*[set(p) for p in per]))
        avg = {m: float(np.mean([p[m] for p in per])) for m in members}
        row = {"median": float(np.median(list(avg.values()))), "mean": float(np.mean(list(avg.values()))),
               "per_run_median": [float(np.median([p[m] for m in members])) for p in per],
               "n_members": len(members), "per_member": avg}
        report["betas"][str(beta)] = row
        print(f"{beta:>6} {row['median']:>15.3f} {row['mean']:>6.3f}   "
              + " ".join(f"{x:.3f}" for x in row["per_run_median"]) + f"   {len(members)}", flush=True)
    best = min(report["betas"], key=lambda b: report["betas"][b]["median"])
    report.update(floor=floor, chosen=best)
    print(f"real-real floor {floor:.3f};  chosen beta (lowest median detectability): {best}")
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
