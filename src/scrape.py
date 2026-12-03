"""Download premier-class race and qualifying results from the public MotoGP results API.

Source: https://api.motogp.pulselive.com/motogp/v1/results (the same API motogp.com uses).
Responses are cached in data/raw/ so re-runs don't hit the API again.

Output: data/sessions.csv with one row per rider per session (race, qualifying or sprint).
"""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

API = "https://api.motogp.pulselive.com/motogp/v1/results"
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PREMIER_LEGACY_ID = 3  # "MotoGP" today, "500cc" before 2002
KEEP_TYPES = {"RAC", "Q", "QP", "SPR"}

session = requests.Session()
session.headers["User-Agent"] = "motogp-podium-predictor (student project)"


def get(path, **params):
    key = hashlib.md5((path + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    cache = RAW / f"{key}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    for attempt in range(4):
        try:
            r = session.get(f"{API}/{path}", params=params, timeout=30)
            r.raise_for_status()
            data = r.json()
            cache.write_text(json.dumps(data))
            return data
        except requests.RequestException:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed: {path} {params}")


def lap_seconds(t):
    """'1:52.345' -> 112.345"""
    if not t or not isinstance(t, str):
        return None
    try:
        parts = t.split(":")
        return sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts)))
    except ValueError:
        return None


def event_rows(season_year, event):
    cats = get("categories", eventUuid=event["id"])
    cat = next((c for c in cats if c.get("legacy_id") == PREMIER_LEGACY_ID), None)
    if cat is None:
        return []
    rows = []
    for s in get("sessions", eventUuid=event["id"], categoryUuid=cat["id"]):
        if s["type"] not in KEEP_TYPES:
            continue
        cls = get(f"session/{s['id']}/classification", test="false").get("classification") or []
        for c in cls:
            rider, team = c.get("rider") or {}, c.get("team") or {}
            best = c.get("best_lap") or {}
            rows.append({
                "year": season_year,
                "event_id": event["id"],
                "event": event.get("name"),
                "circuit": (event.get("circuit") or {}).get("name"),
                "date": event.get("date_start"),
                "session_type": s["type"],
                "session_number": s.get("number"),
                "rider_id": rider.get("id"),
                "rider": rider.get("full_name"),
                "team": team.get("name"),
                "constructor": (c.get("constructor") or {}).get("name"),
                "position": c.get("position"),
                "points": c.get("points"),
                "status": c.get("status"),
                "best_lap_s": lap_seconds(best.get("time")),
                "race_time": c.get("time"),
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-year", type=int, default=2002)
    ap.add_argument("--to-year", type=int, default=2026)
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    seasons = [s for s in get("seasons") if args.from_year <= s["year"] <= args.to_year]
    jobs = []
    for s in sorted(seasons, key=lambda s: s["year"]):
        events = [e for e in get("events", seasonUuid=s["id"], isFinished="true") if not e.get("test")]
        print(f"{s['year']}: {len(events)} events")
        jobs += [(s["year"], e) for e in events]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda j: event_rows(*j), jobs))
    df = pd.DataFrame([r for rows in results for r in rows])
    out = ROOT / "data" / "sessions.csv"
    df.to_csv(out, index=False)
    print(f"wrote {len(df):,} rows -> {out}")


if __name__ == "__main__":
    main()
