"""EXPERIMENT 22 (question pool, generation and selection rules declared before any answer is scored;
point-in-time caches): did the questions we happened to write first leave accuracy on the table?
Answer a larger pool at every meeting and let WALK-FORWARD rules choose among questions.

POOL (written once, before generation; plain wording, no leading terms; never edited after scoring):
  VOTE   25 mirrored cut/hike pairs = the 5 canonical pairs (CUT_BATTERY / HIKE_BATTERY) + 20 new
  NEUT   25 direction-neutral rate questions; one answer, parsed for BOTH support-a-cut and support-a-hike
  STANCE 50 hawk-dove stance questions = the 15 canonical (curated[:15]) + 35 new, balanced in direction
  REP    the 5 canonical pairs re-asked three more times (same prompt, temperature 0.2): separates "more
         distinct questions" from "more samples of the same question"
Generation is identical to the canonical pipelines: VOTE/NEUT/REP via vote_battery.generate_battery_at
(recency retrieval beta=0.6, tau=2 yr); STANCE via retrieval_cv._gen_meeting at beta=0 (the index's
setting). Point-in-time corpus and briefing throughout; the canonical parse prompt.

VOTE side. An item is one pair or one neutral question: per member, a hike vote and a cut vote. A set of
items gives each member's support shares -> canonical forecast (member-debiased anomalies, hazard prior,
zero-lower-bound rule, lambda re-fit walk-forward).
STANCE side. An item is one stance question: committee mean of its answers projected on the fixed
hawk-dove axis -> gap to the rate (experiment 20 "S1 gap") -> same forecast with f = [-z, 0, z].

RESULTS (hindsight-free; full-record 2019-26 log-loss and RPS, accuracy 2022+), per side:
  R1  ALL       every item in the pool, no selection (VOTE: 50 pair+neutral items; STANCE: 50)
  R2  WF-TOPK   at meeting t rank items by the log-loss of their single-item forecasts on meetings before
                t and use the top k; k chosen at t by the past log-loss of each top-k procedure's own
                earlier walk-forward forecasts
  R3  (VOTE) noise vs diversity at matched answer counts: canonical x1 | canonical x4 (REP) |
      5 random new pairs | 20 new pairs
  R4  descriptive curve over random k-subsets (as experiment 21)
Fixed item sets other than ALL (pairs only, neutral only, canonical, single items) are diagnostics.

Run:  python paper/experiments/question_pool.py generate   (API spend, ~$30)
      python paper/experiments/question_pool.py score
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
from fomc_personas import macro, roles     # noqa: E402
import fig_index as F                      # noqa: E402
import probability_index as PI            # noqa: E402
import retrieval_cv as RCV                 # noqa: E402
import hawkdove_forecast as H              # noqa: E402
import vote_battery as V                   # noqa: E402
from cut_battery import CUT_BATTERY        # noqa: E402

from fomc_personas.persona import BETA as B, TAU as BTAU   # noqa: E402
# Every answer at retrieval recency weight B (persona.BETA = 1.5). The original experiment ran at 0.6 (vote
# side) and 0 (stance side); its caches stay in qpool/<name>/ and qpool/parse/, its results in OUT.
POOL = ROOT / "paper" / ".cache" / "qpool"
PARSE = POOL / f"parse_b{B}"
BETA0 = F.CACHE.parent / "retrieval_cv" / f"beta{B}_tau{BTAU}_pit"   # the site index's 15 stance answers
N_REP = 3
VOTE_K = (1, 3, 5, 10, 20, 30, 50)
STANCE_K = (1, 3, 5, 10, 15, 25, 35, 50)
N_SUB = 40
RNG = np.random.default_rng(0)
OUT = ROOT / "paper" / ".cache" / "history" / "exp22_question_pool.json"

# (cut wording, hike wording). FIXED -- written once, before generation.
NEW_PAIRS = [
    ("If you were voting today, would you vote to lower the target range for the federal funds rate?",
     "If you were voting today, would you vote to raise the target range for the federal funds rate?"),
    ("Do current economic conditions call for a reduction in the policy rate at this meeting?",
     "Do current economic conditions call for an increase in the policy rate at this meeting?"),
    ("Should the Committee lower the federal funds rate at this meeting?",
     "Should the Committee raise the federal funds rate at this meeting?"),
    ("Would you favor a cut in the federal funds rate at the upcoming meeting?",
     "Would you favor a hike in the federal funds rate at the upcoming meeting?"),
    ("Should the Committee ease monetary policy at this meeting?",
     "Should the Committee tighten monetary policy at this meeting?"),
    ("Given the latest inflation and labor market data, is a 25 basis point reduction appropriate at "
     "this meeting?",
     "Given the latest inflation and labor market data, is a 25 basis point increase appropriate at "
     "this meeting?"),
    ("Should this meeting's statement announce a lower target range for the federal funds rate?",
     "Should this meeting's statement announce a higher target range for the federal funds rate?"),
    ("Would you recommend that the Committee cut rates at this meeting?",
     "Would you recommend that the Committee raise rates at this meeting?"),
    ("Do you support lowering the policy rate at this FOMC meeting?",
     "Do you support raising the policy rate at this FOMC meeting?"),
    ("Is a reduction in the federal funds rate appropriate at this meeting?",
     "Is an increase in the federal funds rate appropriate at this meeting?"),
    ("Should the target range for the federal funds rate be lowered at this meeting?",
     "Should the target range for the federal funds rate be raised at this meeting?"),
    ("Would a rate cut at this meeting be consistent with the goals of maximum employment and price "
     "stability?",
     "Would a rate hike at this meeting be consistent with the goals of maximum employment and price "
     "stability?"),
    ("Based on the economic outlook, should the Committee reduce the policy rate at this meeting?",
     "Based on the economic outlook, should the Committee increase the policy rate at this meeting?"),
    ("Is it appropriate for the Committee to lower interest rates at this meeting?",
     "Is it appropriate for the Committee to raise interest rates at this meeting?"),
    ("Would you vote in favor of a rate cut at this meeting?",
     "Would you vote in favor of a rate hike at this meeting?"),
    ("Should the Committee move to a lower federal funds rate at this meeting?",
     "Should the Committee move to a higher federal funds rate at this meeting?"),
    ("Does the current outlook for inflation and employment support a rate cut at this meeting?",
     "Does the current outlook for inflation and employment support a rate hike at this meeting?"),
    ("Should monetary policy be eased at the coming FOMC meeting?",
     "Should monetary policy be tightened at the coming FOMC meeting?"),
    ("Would you support a decision to lower the federal funds rate at this meeting?",
     "Would you support a decision to raise the federal funds rate at this meeting?"),
    ("Is this the right meeting for the Committee to cut rates?",
     "Is this the right meeting for the Committee to raise rates?"),
]
NEUTRAL = [
    "What action should the Committee take on the federal funds rate at its upcoming meeting: cut, hold, "
    "or hike?",
    "What will you advocate for at this FOMC meeting regarding the policy rate?",
    "What policy decision do you think is appropriate at this meeting?",
    "Should the Committee change the federal funds rate at this meeting, and if so, in which direction?",
    "Where should the target range for the federal funds rate be set at this meeting relative to its "
    "current level?",
    "How would you vote on the federal funds rate at this meeting?",
    "What is your preferred setting for the federal funds rate at this meeting?",
    "Should the federal funds rate go up, go down, or stay the same at this meeting?",
    "What change, if any, to the target range for the federal funds rate do you favor at this meeting?",
    "What decision on interest rates do you expect to support at this meeting?",
    "Given current economic conditions, what should the Committee do with the policy rate at this meeting?",
    "What should the Committee's statement say about the target range for the federal funds rate at this "
    "meeting?",
    "Would you favor raising, holding, or lowering the federal funds rate at this meeting?",
    "What is your view on the appropriate federal funds rate decision at this meeting?",
    "How should the Committee adjust, if at all, the stance of monetary policy at this meeting?",
    "What would you recommend the Committee decide on rates at this meeting?",
    "Based on the latest data, what is the appropriate policy rate action at this meeting?",
    "At this meeting, should the Committee cut, hold, or raise the target range for the federal funds rate?",
    "What interest rate decision best fits the current outlook for inflation and employment?",
    "What is your position on the federal funds rate heading into this meeting?",
    "If you were voting today, what decision on the federal funds rate would you vote for?",
    "What policy rate decision would be most appropriate at this FOMC meeting?",
    "How should the target range for the federal funds rate change at this meeting, if at all?",
    "What do you think the Committee should decide about interest rates at this meeting?",
    "Given the outlook, should the policy rate be raised, left unchanged, or lowered at this meeting?",
]
NEW_STANCE = [
    "Do you believe the current stance of monetary policy is restrictive?",
    "Do you believe the current stance of monetary policy is accommodative?",
    "Do you believe inflation will return to 2 percent without further policy action?",
    "Do you believe the risks to inflation are tilted to the upside?",
    "Do you believe the risks to employment are tilted to the downside?",
    "Do you believe the labor market is tighter than is consistent with stable inflation?",
    "Do you believe the labor market is weaker than is consistent with maximum employment?",
    "Do you believe the federal funds rate is above its neutral level?",
    "Do you believe the federal funds rate is below its neutral level?",
    "Do you believe inflation expectations are well anchored?",
    "Do you believe the Federal Reserve should place more weight on inflation than on employment at "
    "present?",
    "Do you believe the Federal Reserve should place more weight on employment than on inflation at "
    "present?",
    "Do you believe the economy is growing faster than its long-run potential?",
    "Do you believe the economy is growing more slowly than its long-run potential?",
    "Do you believe the federal funds rate should be higher a year from now?",
    "Do you believe the federal funds rate should be lower a year from now?",
    "Do you believe the Federal Reserve should reduce the size of its balance sheet?",
    "Do you believe inflation is likely to be above 2 percent a year from now?",
    "Do you believe unemployment is likely to rise over the next year?",
    "Do you believe current wage growth is consistent with 2 percent inflation?",
    "Do you believe current inflation is mainly driven by temporary factors?",
    "Do you believe monetary policy is well positioned for the current outlook?",
    "Do you believe the costs of inflation above target currently exceed the costs of higher unemployment?",
    "Do you believe the costs of higher unemployment currently exceed the costs of inflation above target?",
    "Do you believe financial conditions are tight?",
    "Do you believe financial conditions are loose?",
    "Do you believe the next change in the federal funds rate is more likely to be an increase than a "
    "decrease?",
    "Do you believe the next change in the federal funds rate is more likely to be a decrease than an "
    "increase?",
    "Do you believe consumer spending is strong?",
    "Do you believe services inflation is above levels consistent with 2 percent inflation?",
    "Do you believe the Committee should keep the federal funds rate at its current level for some time?",
    "Do you believe demand in the economy is exceeding supply?",
    "Do you believe supply constraints are holding inflation up?",
    "Do you believe the economy is at risk of a recession over the next year?",
    "Do you believe price stability has been achieved?",
]


def batteries():
    """{name: (questions, [parse directions])} -- every generated vote-side file family."""
    b = {"cut_orig": (CUT_BATTERY, ["cut"]), "hike_orig": (V.HIKE_BATTERY, ["hike"]),
         "cut_new": ([c for c, _ in NEW_PAIRS], ["cut"]),
         "hike_new": ([h for _, h in NEW_PAIRS], ["hike"]),
         "neutral": (NEUTRAL, ["cut", "hike"])}
    for r in range(1, N_REP + 1):
        b[f"cut_rep{r}"] = (CUT_BATTERY, ["cut"])
        b[f"hike_rep{r}"] = (V.HIKE_BATTERY, ["hike"])
    return b


def meeting_dates():
    return sorted(p.stem.split("_", 1)[1] for p in (ROOT / "paper" / ".cache" / "hike_battery_b0.6").glob("resp_*.json"))


def generate():
    V.BETA = B
    df = fp.load_chunks(embeddings="cached")
    bios = fp.load_bios()
    series = macro.load_fred()
    qv_stance = fp.embed(NEW_STANCE)
    for d in meeting_dates():
        for name, (qs, dirs) in batteries().items():
            rp = POOL / f"{name}_b{B}" / f"resp_{d}.json"
            V.generate_battery_at(df, bios, series, qs, d, rp)
            for direction in dirs:
                V.parse_file(direction, rp, PARSE / f"{name}_{direction}_{d}.json")
        sp = POOL / f"stance_new_b{B}" / f"resp_{d}.json"
        if not sp.exists():
            df_t = F._public_asof(df, d)
            rost = [m for m in F._roster(df_t) if roles.office_at(m, d) is not None]
            _, briefing = macro.macro_briefing(series, d)
            resp = RCV._gen_meeting(df_t, rost, bios, briefing, NEW_STANCE, qv_stance, d, B, BTAU)
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(json.dumps(resp))
        print(f"  {d} done", flush=True)


# ---------------------------------------------------------------------------------------- scoring
def load_vote_items(dates):
    """{item: {date: {member: (hike vote or nan, cut vote or nan)}}}, votes 1 = support, 0 = oppose."""
    def votes(path):
        return {m: {int(q): (np.nan if v == "unclear" else float(v == "support")) for q, v in qs.items()}
                for m, qs in json.loads(Path(path).read_text()).items()}

    def items_from(hike_path, cut_path, n, tag, items):
        for d in dates:
            h, c = votes(hike_path(d)), votes(cut_path(d))
            for qi in range(n):
                items.setdefault(f"{tag}{qi}", {})[d] = {
                    m: (h.get(m, {}).get(qi, np.nan), c.get(m, {}).get(qi, np.nan)) for m in set(h) | set(c)}

    P = PARSE
    items = {}
    items_from(lambda d: P / f"hike_orig_hike_{d}.json", lambda d: P / f"cut_orig_cut_{d}.json",
               5, "ORIG", items)
    for r in range(1, N_REP + 1):
        items_from(lambda d: P / f"hike_rep{r}_hike_{d}.json", lambda d: P / f"cut_rep{r}_cut_{d}.json",
                   5, f"REP{r}.", items)
    items_from(lambda d: P / f"hike_new_hike_{d}.json", lambda d: P / f"cut_new_cut_{d}.json",
               len(NEW_PAIRS), "NEW", items)
    items_from(lambda d: P / f"neutral_hike_{d}.json", lambda d: P / f"neutral_cut_{d}.json",
               len(NEUTRAL), "NEUT", items)
    return items


def load_stance_items(dates, u):
    """{item: committee-mean projection per meeting (array over dates)} for the 50 stance questions."""
    out = {}
    for tag, cdir, n in (("ST", BETA0, 15), ("STN", POOL / f"stance_new_b{B}", len(NEW_STANCE))):
        cols = np.full((len(dates), n), np.nan)
        for i, d in enumerate(dates):
            resp = json.loads((cdir / f"resp_{d}.json").read_text())
            members = []
            for rs in resp.values():
                rs = rs[:n]
                v = np.full(n, np.nan)
                ok = [j for j, r in enumerate(rs) if r]
                if ok:
                    v[ok] = fp.embed([rs[j] for j in ok]) @ u
                members.append(v)
            cols[i] = np.nanmean(np.vstack(members), axis=0)
        for j in range(n):
            out[f"{tag}{j}"] = cols[:, j]
    return out


def support(items, names, dates):
    """{date: {member: (s_hike, s_cut)}} -- each member's support shares over the given items."""
    sup = {}
    for d in dates:
        acc = {}
        for n in names:
            for m, (h, c) in items[n][d].items():
                a = acc.setdefault(m, ([], []))
                a[0].append(h)
                a[1].append(c)
        sup[d] = {}
        for m, (hs, cs) in acc.items():
            hs, cs = np.array(hs), np.array(cs)
            if np.isnan(hs).all() and np.isnan(cs).all():
                continue
            sup[d][m] = (np.nanmean(hs) if not np.isnan(hs).all() else np.nan,
                         np.nanmean(cs) if not np.isnan(cs).all() else np.nan)
    return sup


def score():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + macro.completed_live_meetings()
    b = PI.build()
    dates, y = b["dates"], b["y"]
    series = macro.load_fred()
    L = np.array([macro.macro_briefing(series, d)[0]["target_upper"] for d in dates], float)
    zero = np.zeros(len(dates))
    full = np.array([d >= "2019" for d in dates])
    win = np.array([d >= "2022" for d in dates])
    chg = np.concatenate([[False], y[1:] != y[:-1]])
    idx = np.array([PI.CLS.index(v) for v in y])
    ok = ~np.isnan(b["P"][:, 0])
    first = int(np.where(ok)[0][0])

    def pointwise_ll(P):
        return np.where(ok, -np.log(P[np.arange(len(idx)), idx] + 1e-12), 0.0)

    def acc(P, m):
        m = m & ~np.isnan(P[:, 0])
        pred = np.array(PI.CLS)[np.argmax(np.nan_to_num(P, nan=-1), 1)]
        return f"{int((pred[m] == y[m]).sum())}/{int(m.sum())}"

    report = {}

    def row(name, P):
        ll, rps = PI.logloss(P, y, full), PI.rps(P, y, full)
        report[name] = {"ll": ll, "rps": rps, "acc22": acc(P, win), "acc_chg": acc(P, win & chg)}
        print(f"{name:<38} {ll:>7.3f} {rps:>6.3f} {acc(P, win):>6} {acc(P, win & chg):>5}")

    def wf_topk(pool, forecast, k_grid, tag):
        single = {n: pointwise_ll(forecast([n])) for n in pool}
        topk_P = {k: np.full((len(dates), 3), np.nan) for k in k_grid}
        last = None
        for t in np.where(ok)[0]:
            ranked = sorted(pool, key=lambda n: single[n][first:t].sum()) if t > first else list(pool)
            for k in k_grid:
                topk_P[k][t] = forecast(ranked[:k])[t]
            last = ranked
        sel_P, picks = np.full((len(dates), 3), np.nan), []
        for t in np.where(ok)[0]:
            k = (min(k_grid, key=lambda k: pointwise_ll(topk_P[k])[first:t].sum()) if t > first
                 else k_grid[-1])
            sel_P[t] = topk_P[k][t]
            picks.append(k)
        for k in k_grid:
            row(f"  {tag} top-{k} (diagnostic)", topk_P[k])
        row(f"R2 {tag} WF-TOPK (k chosen WF)", sel_P)
        print("      k picks: " + ", ".join(f"{k} x{picks.count(k)}" for k in sorted(set(picks))))
        print(f"      top-5 at the last meeting: {last[:5]}")

    def curve(pool, forecast, ks, tag):
        out = {}
        for k in ks:
            subs = [pool] if k == len(pool) else \
                [sorted(RNG.choice(pool, k, replace=False).tolist()) for _ in range(N_SUB)]
            lls = np.array([PI.logloss(forecast(s), y, full) for s in subs])
            out[k] = {"mean": lls.mean(), "p10": np.percentile(lls, 10), "p90": np.percentile(lls, 90)}
            print(f"  k={k:>2}  LL {lls.mean():.3f}  (p10 {out[k]['p10']:.3f}, p90 {out[k]['p90']:.3f})",
                  flush=True)
        report[f"curve {tag}"] = out

    def singles(pool, forecast):
        for n in sorted(pool, key=lambda n: PI.logloss(forecast([n]), y, full)):
            print(f"  {n:<7} {PI.logloss(forecast([n]), y, full):.3f}")

    # ------------------------------------------------------------------ VOTE side
    items = load_vote_items(dates)
    vcache = {}

    def vote_fc(names):
        key = tuple(sorted(names))
        if key not in vcache:
            sha, sca = PI.anomaly_series(support(items, key, dates), dates)
            vcache[key] = PI.with_history(y, np.stack([sca, zero, sha], 1), b["zlb"])[0]
        return vcache[key]

    orig = [f"ORIG{i}" for i in range(5)]
    new = [f"NEW{i}" for i in range(len(NEW_PAIRS))]
    neut = [f"NEUT{i}" for i in range(len(NEUTRAL))]
    vpool = orig + new + neut
    print(f"{'=== VOTE side':<38} {'LL full':>7} {'RPS':>6} {'acc22+':>6} {'@chg':>5}")
    row("canonical (reference)", b["P"])
    row("5 canonical pairs (diagnostic)", vote_fc(orig))
    row("25 pairs (diagnostic)", vote_fc(orig + new))
    row("25 neutral (diagnostic)", vote_fc(neut))
    row("R1 VOTE ALL (50 items)", vote_fc(vpool))
    wf_topk(vpool, vote_fc, VOTE_K, "VOTE")
    print("--- R3: noise vs diversity ---")
    row("canonical x4 (same 5 pairs, 4 samples)",
        vote_fc(orig + [f"REP{r}.{i}" for r in range(1, N_REP + 1) for i in range(5)]))
    lls = [PI.logloss(vote_fc(sorted(RNG.choice(new, 5, replace=False).tolist())), y, full)
           for _ in range(N_SUB)]
    print(f"{'5 random new pairs (mean of 40)':<38} {np.mean(lls):>7.3f}   "
          f"p10 {np.percentile(lls, 10):.3f} p90 {np.percentile(lls, 90):.3f}")
    report["5 random new pairs (mean)"] = {"ll": float(np.mean(lls))}
    row("20 new pairs", vote_fc(new))
    print("--- R4: random k-subsets of the 50 vote items ---")
    curve(vpool, vote_fc, (1, 2, 3, 5, 8, 12, 20, 30, 40, 50), "VOTE")
    print("--- single vote items (diagnostic) ---")
    singles(vpool, vote_fc)

    # ------------------------------------------------------------------ STANCE side
    st = load_stance_items(dates, fp.axis(fp.load_anchors()))
    scache = {}

    def stance_fc(names):
        key = tuple(sorted(names))
        if key not in scache:
            x = np.nanmean(np.vstack([st[n] for n in key]), axis=0)
            z = PI.zwf(H.gap(x, L))
            scache[key] = PI.with_history(y, np.stack([-z, zero, z], 1), b["zlb"])[0]
        return scache[key]

    spool = [f"ST{i}" for i in range(15)] + [f"STN{i}" for i in range(len(NEW_STANCE))]
    print(f"\n{'=== STANCE side (gap to rate)':<38} {'LL full':>7} {'RPS':>6} {'acc22+':>6} {'@chg':>5}")
    row("15 canonical stance q (diagnostic)", stance_fc(spool[:15]))
    row("35 new stance q (diagnostic)", stance_fc(spool[15:]))
    row("R1 STANCE ALL (50)", stance_fc(spool))
    wf_topk(spool, stance_fc, STANCE_K, "STANCE")
    print("--- R4: random k-subsets of the 50 stance questions ---")
    curve(spool, stance_fc, (1, 3, 5, 10, 15, 20, 30, 40, 50), "STANCE")
    print("--- single stance items (diagnostic) ---")
    singles(spool, stance_fc)

    OUT.write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    {"generate": generate, "score": score}[sys.argv[1]]()
