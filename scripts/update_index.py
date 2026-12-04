#!/usr/bin/env python3
"""Weekly index update: extend the index over completed FOMC meetings and forecast the next one.

Run weekly by CI after the corpus refresh (and safe to run any time by hand):

  1. merge new FRED observations into the cached macro series;
  2. completed live meetings (macro.completed_live_meetings: date passed AND the target series
     already carries the outcome) missing from the hawk-dove caches are generated
     (retrieval_cv/beta1.5_tau2.0_pit + figure_index_pit_b1.5 noc/vote) -- the site's index chart;
  3. the same meetings get the 25 neutral rate questions ("cut, hold, or hike?", recency retrieval)
     and their parses -- the inputs of the probabilistic forecast (paper/experiments/final_forecast.py);
  4. the NEXT scheduled meeting is forecast from this week's data: every persona answers the neutral
     questions with the corpus and briefing as of today; two readings of those answers (the stated
     decision, and the hawk-dove projection relative to the rate) each tilt the decision-history
     hazard prior, and the published P(cut) / P(hold) / P(hike) is their average. Written with the
     walk-forward history to paper/.cache/live_forecast/forecast.json, and upserted (keyed by meeting
     and as-of date) into paper/.cache/live_forecast/archive.json -- every estimate ever published,
     with the realized decision filled in once a meeting has happened;
  5. outputs for the workflow: new_meetings=true|false and changed=true|false (new meeting OR a
     new weekly forecast), so CI knows whether to commit caches and re-publish the site data.

Everything cached is skipped, so a quiet week costs one battery run (~475 short generations).
The paper's frozen FOMC_MEETINGS list and its published caches are never modified, only extended.
"""
import datetime as _dt
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "paper", ROOT / "paper" / "experiments"):
    sys.path.insert(0, str(p))

import fomc_personas as fp                 # noqa: E402
from fomc_personas.persona import BETA as PBETA, TAU as PTAU   # noqa: E402
from fomc_personas import macro            # noqa: E402
import fig_index as F                      # noqa: E402
import retrieval_cv as R                   # noqa: E402
import vote_battery as V                   # noqa: E402
import final_forecast as FF                # noqa: E402

V.BETA = FF.BETA                           # neutral-question retrieval uses the forecast's beta
BETA_DIR = R.CACHE / f"beta{PBETA}_tau{PTAU}_pit"
LIVE_DIR = ROOT / "paper" / ".cache" / "live_forecast"
DIRECTIONS = ("hike", "cut")


def _live_files(tag):
    return (LIVE_DIR / f"neutral_b{FF.BETA}_resp_{tag}.json",
            {k: LIVE_DIR / f"neutral_b{FF.BETA}_{k}_parse_{tag}.json" for k in DIRECTIONS})


def _emit(**flags) -> None:
    out = os.environ.get("GITHUB_OUTPUT")
    for k, v in flags.items():
        line = f"{k}={'true' if v else 'false'}"
        print(line)
        if out:
            with open(out, "a") as f:
                f.write(line + "\n")


def _archive(out, dec):
    """Upsert this week's estimate into the published-estimate archive and fill in realized decisions.
    Entries written by earlier methods are kept as published (their "method" says which)."""
    apath = LIVE_DIR / "archive.json"
    arch = json.loads(apath.read_text()) if apath.exists() else []
    entry = {k: out[k] for k in ("meeting", "asof", "p_cut", "p_hold", "p_hike", "components")}
    entry.update(method="neutral", published=_dt.date.today().isoformat())
    arch = [e for e in arch if (e["meeting"], e["asof"]) != (out["meeting"], out["asof"])] + [entry]
    for e in arch:
        label = (dec.get(e["meeting"]) or {}).get("label")
        if label in ("cut", "hold", "hike"):
            e["outcome"] = label
    apath.write_text(json.dumps(sorted(arch, key=lambda e: (e["asof"], e["meeting"])), indent=1))


def next_meeting(completed, today):
    """First scheduled decision date after the last completed meeting that is on/after today."""
    last = completed[-1] if completed else ""
    for d in macro.LIVE_DECISIONS:
        if d > last and d >= today:
            return d
    return None


def main() -> None:
    today = os.environ.get("INDEX_ASOF") or _dt.date.today().isoformat()
    print("refreshing FRED ...")
    macro.refresh_fred()
    series = macro.load_fred()
    live = macro.completed_live_meetings(series, today=today)
    print("completed live meetings:", live)
    # --backfill: fill gaps for EVERY meeting (paper window + live), not just live ones -- used after
    # a corpus change to regenerate all caches (see paper/regenerate.sh).
    backfill = "--backfill" in sys.argv
    scope = list(macro.FOMC_MEETINGS) + live if backfill else live

    def _missing_hawkdove():
        miss = set()
        for d in scope:
            if not (BETA_DIR / f"resp_{d}.json").exists():
                miss.add(d)
            for tag in (f"resp_{d}_noc", f"vote_{d}"):
                if not (F.CACHE / f"{tag}.json").exists():
                    miss.add(d)
        return sorted(miss)

    def _missing_votes():
        return sorted({d for d in scope for f in [FF.backtest_files(d)[0], *FF.backtest_files(d)[1].values()]
                       if not f.exists()})

    nxt = next_meeting(live, today)
    fc_tag = f"{nxt}_asof_{today}" if nxt else None
    need_forecast = bool(nxt) and not all(f.exists() for f in _live_files(fc_tag)[1].values())
    missing_hd, missing_votes = _missing_hawkdove(), _missing_votes()
    print("missing hawk-dove:", missing_hd, " missing neutral questions:", missing_votes,
          " next meeting:", nxt, " forecast needed:", need_forecast)

    macro.FOMC_MEETINGS = list(macro.FOMC_MEETINGS) + live
    dec = macro.decisions(series)
    if missing_hd or missing_votes or need_forecast:
        df = fp.load_chunks(embeddings="cached")
        bios = fp.load_bios()

        if missing_hd:
            u = fp.axis(fp.load_anchors())
            R.index_series(df, dec, bios, u, PBETA, PTAU)   # -> BETA_DIR (site chart)
            F._index_series(df, dec, bios, u, condition=False)  # -> figure_index_pit resp_*_noc
            F._direct_vote(df, dec, bios)                       # -> figure_index_pit vote_*

        for d in missing_votes:                                 # backtest-identical (asof = meeting)
            rp, pp = FF.backtest_files(d)
            V.generate_battery_at(df, bios, series, FF.QUESTIONS, d, rp)
            for direction in DIRECTIONS:
                V.parse_file(direction, rp, pp[direction])
            print(f"  neutral questions: {d}")

        if need_forecast:                                       # live: corpus + briefing as of today
            rp, pp = _live_files(fc_tag)
            V.generate_battery_at(df, bios, series, FF.QUESTIONS, nxt, rp, asof=today)
            for direction in DIRECTIONS:
                V.parse_file(direction, rp, pp[direction])
            print(f"  live forecast questions: {fc_tag}")

    still = [d for d in _missing_hawkdove() + _missing_votes()]
    if still:
        raise SystemExit(f"generation incomplete for {sorted(set(still))} -- not marking success")

    wrote_forecast = False
    if nxt:
        rp, pp = _live_files(fc_tag)
        b = FF.build({"date": nxt, "resp": rp, "parse": pp})
        P, dates = b["P"], b["dates"]
        pending = b["support"][nxt]
        r4 = lambda v: round(float(v), 4)
        hist = [{"date": d, "label": b["dec"][d]["label"],
                 "p_cut": r4(P[i, 0]), "p_hold": r4(P[i, 1]), "p_hike": r4(P[i, 2])}
                for i, d in enumerate(dates[:-1]) if d >= "2022" and not np.isnan(P[i, 0])]
        out = {
            "meeting": nxt, "asof": today,
            "p_cut": r4(P[-1, 0]), "p_hold": r4(P[-1, 1]), "p_hike": r4(P[-1, 2]),
            "components": {name: {"p_cut": r4(b[key][-1, 0]), "p_hold": r4(b[key][-1, 1]),
                                  "p_hike": r4(b[key][-1, 2])}
                           for name, key in (("vote", "P_vote"), ("hawkdove", "P_hd"))},
            "s_hike": r4(np.mean([v[0] for v in pending.values()])),
            "s_cut": r4(np.mean([v[1] for v in pending.values()])),
            "n_members": len(pending), "n_questions": len(FF.QUESTIONS),
            "last_decision": dates[-2], "history": hist,
        }
        LIVE_DIR.mkdir(parents=True, exist_ok=True)
        fpath = LIVE_DIR / "forecast.json"
        prev = json.loads(fpath.read_text()) if fpath.exists() else {}
        wrote_forecast = {k: prev.get(k) for k in out} != out
        fpath.write_text(json.dumps(out, indent=1))
        _archive(out, b["dec"])
        print(f"forecast {nxt} (as of {today}): P(cut)={out['p_cut']:.2f} "
              f"P(hold)={out['p_hold']:.2f} P(hike)={out['p_hike']:.2f}  [{len(pending)} members]")

    new = bool(missing_hd or missing_votes)
    _emit(new_meetings=new, changed=new or wrote_forecast)


if __name__ == "__main__":
    main()
