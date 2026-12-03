"""FRED macro data, the as-of-date market briefing c^(t), and realized per-meeting decisions.

All data comes from the public FRED CSV endpoint (no API key). Series are cached under the gitignored
cache so figures don't refetch.
"""
from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path

import pandas as pd
import requests

CACHE = Path(os.environ.get("FOMC_CACHE", Path(__file__).resolve().parent.parent / ".cache")) / "fred"

FOMC_MEETINGS = [
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13", "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    "2020-01-29", "2020-03-15", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
]

FRED_SERIES = {
    "target": "DFEDTARU",   # fed funds target range, upper bound (daily)
    "cpi": "CPIAUCSL",      # CPI all items (monthly index) -> YoY
    "core_pce": "PCEPILFE", # core PCE price index (monthly) -> YoY
    "unrate": "UNRATE",     # unemployment rate (monthly, %)
}

# Decision (second-day) dates of scheduled FOMC meetings AFTER the paper's frozen 2018-2025 window.
# The live index (website) extends over the completed subset of these; the paper's FOMC_MEETINGS
# list above is never modified. Source: federalreserve.gov tentative meeting calendars.
LIVE_DECISIONS = [
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29",
    "2026-09-16", "2026-10-28", "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28",
    "2027-09-15", "2027-10-27", "2027-12-08",
]


def completed_live_meetings(series=None, today=None):
    """Live decision dates that have concluded AND whose outcome is observable in the FRED target
    series (an observation on/after the decision date). The second condition is what prevents a
    not-yet-decided meeting from being mislabeled 'hold' by the as-of target fallback."""
    import datetime as _dt
    if series is None:
        series = load_fred()
    today = today or _dt.date.today().isoformat()
    last_obs = max(series.get("target") or [""])
    out = [d for d in LIVE_DECISIONS if d <= today and d <= last_obs]
    if today > LIVE_DECISIONS[-1]:
        print(f"! FOMC calendar exhausted ({LIVE_DECISIONS[-1]}) -- extend macro.LIVE_DECISIONS")
    return out


def refresh_fred(y0=2025, y1=None):
    """Merge NEW FRED observations into the local cache; existing values are left byte-identical so
    the paper's cached series are never disturbed. Best-effort: a network failure leaves the cache
    as-is."""
    import datetime as _dt
    y1 = y1 or _dt.date.today().year
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, sid in FRED_SERIES.items():
        cp = CACHE / f"{name}.json"
        existing = json.loads(cp.read_text()) if cp.exists() else {}
        try:
            if name == "target":                        # daily -> fetch year by year (long ranges 404)
                fresh = {}
                for y in range(y0, y1 + 1):
                    fresh.update(_fred(sid, f"{y}-01-01", f"{y}-12-31"))
            else:                                        # monthly
                fresh = _fred(sid, f"{y0}-01-01", f"{y1}-12-31")
        except Exception as e:                           # pragma: no cover - network hiccup
            print(f"  ! could not refresh {name}: {e}")
            continue
        added = sorted(k for k in fresh if k not in existing)
        existing.update({k: fresh[k] for k in added})
        cp.write_text(json.dumps(existing))
        if added:
            print(f"  + {name}: {len(added)} new obs (through {max(existing)})")



def _fred(series_id, start="2016-01-01", end=None):
    """Fetch a FRED series as a {date: float} dict via the public CSV endpoint."""
    if end is None:
        import datetime as _dt
        end = _dt.date.today().isoformat()
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}&coed={end}"
    raw = requests.get(url, timeout=40).text
    out = {}
    for row in csv.DictReader(io.StringIO(raw)):
        date = row.get("observation_date") or row.get("DATE") or list(row.values())[0]
        val = row.get(series_id) or list(row.values())[1]
        try:
            out[date] = float(val)
        except (ValueError, TypeError):
            continue
    return out


def _fred_yearly(series_id, y0=2016, y1=None):
    """Long daily ranges return empty from the CSV endpoint, so fetch year by year and merge."""
    if y1 is None:
        import datetime as _dt
        y1 = _dt.date.today().year
    out = {}
    for y in range(y0, y1 + 1):
        out.update(_fred(series_id, f"{y}-01-01", f"{y}-12-31"))
    return out


def load_fred(use_cache=True):
    """Return {name: {date: value}} for each FRED series, cached under .cache/fred/."""
    series = {}
    for k, sid in FRED_SERIES.items():
        cp = CACHE / f"{k}.json"
        if use_cache and cp.exists():
            series[k] = json.loads(cp.read_text())
            continue
        series[k] = _fred_yearly(sid) if k == "target" else _fred(sid)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(series[k]))
    return series


def _asof(s, date):
    keys = sorted(k for k in s if k <= date)
    return s[keys[-1]] if keys else None


def _yoy(monthly, date):
    """YoY % change of the latest month (as of date) that has a year-ago observation. Stepping back
    covers gaps in the series: BLS never published October 2025 CPI (government shutdown), so the
    October 2026 print has no comparison and the September 2026 YoY is used until November's."""
    keys = sorted(k for k in monthly if k <= date)
    for latest in reversed(keys):
        y, m, d = latest.split("-")
        prior = f"{int(y) - 1}-{m}-{d}"
        if prior not in monthly:
            cand = [k for k in monthly if k.startswith(f"{int(y) - 1}-{m}")]
            if not cand:
                continue
            prior = cand[0]
        return (monthly[latest] / monthly[prior] - 1.0) * 100.0
    return None


def _known(name, date):
    """The monthly series `name` as it was known on `date` -- as up to date as possible, never future.
      past date:  the ALFRED real-time vintage of `date`: every release out by then, at the values
                  first reported (no later revisions). CPI, PCE and the jobs report come out at 8:30 ET,
                  before a 2:00 pm FOMC decision, so a decision-day release counts. Cached under
                  .cache/fred/vintage/ (committed: the backtest reads pinned inputs).
      today:      a new prediction -- the latest FRED data, fetched fresh (current values, revisions
                  included: all of it is known now). Not cached.
    A failed fetch raises: never silently use a stale or revised series."""
    import datetime as _dt
    asof, today = pd.Timestamp(date).date().isoformat(), _dt.date.today().isoformat()
    if asof > today:
        raise ValueError(f"macro data requested for a future date {asof}")
    sid = FRED_SERIES[name]
    if asof == today:
        out = _fred(sid, f"{int(asof[:4]) - 2}-01-01", asof)
        if not out:
            raise RuntimeError(f"FRED {sid}: empty response")
        return out
    cp = CACHE / "vintage" / name / f"{asof}.json"
    if cp.exists():
        return json.loads(cp.read_text())
    url = (f"https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={sid}&vintage_date={asof}"
           f"&cosd={int(asof[:4]) - 2}-01-01&coed={asof}")
    out = {}
    for row in csv.DictReader(io.StringIO(requests.get(url, timeout=40).text)):
        vals = list(row.values())
        try:
            out[vals[0]] = float(vals[1])
        except (ValueError, TypeError, IndexError):
            continue
    if not out or max(out) > asof:
        raise RuntimeError(f"ALFRED vintage {sid} as of {asof}: bad response ({len(out)} obs)")
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps(out))
    return out


def macro_briefing(series, date):
    """(snapshot dict, briefing string c^(t)) of the conditions known on `date`: inflation and
    unemployment as known then (_known: real-time vintage for a past date, latest data for today);
    the target ceiling in effect on `date` (a decision takes effect the next day, so on a meeting
    date this is the pre-meeting level). A date not yet reached (a pending meeting) gets what is known
    today."""
    import datetime as _dt
    known = min(date, _dt.date.today().isoformat())
    cpi, pce = _yoy(_known("cpi", known), known), _yoy(_known("core_pce", known), known)
    un, tgt = _asof(_known("unrate", known), known), _asof(series["target"], known)
    snap = {"date": date, "cpi_yoy": cpi, "core_pce_yoy": pce, "unrate": un, "target_upper": tgt}
    briefing = (
        f"Current U.S. economic conditions as of {date}: "
        f"CPI inflation is running at about {cpi:.1f}% year over year; "
        f"core PCE inflation is about {pce:.1f}% year over year (the FOMC targets 2%); "
        f"the unemployment rate is {un:.1f}%; "
        f"the current federal funds target range tops out at {tgt:.2f}%."
    )
    return snap, briefing


def decisions(series):
    """Realized per-meeting decision from the target series: {date: {target, before, bps, label}}.
    The new target is effective the day after the decision; compare pre-meeting vs ~a week later."""
    tgt = series["target"]
    out = {}
    for d in FOMC_MEETINGS:
        before = _asof(tgt, d)
        after = _asof(tgt, (pd.Timestamp(d) + pd.Timedelta(days=8)).strftime("%Y-%m-%d"))
        if before is None or after is None:
            out[d] = {"target": after, "before": before, "bps": None, "label": None}
            continue
        bps = round((after - before) * 100)
        out[d] = {"target": after, "before": before, "bps": bps,
                  "label": "hike" if bps > 0 else ("cut" if bps < 0 else "hold")}
    return out
