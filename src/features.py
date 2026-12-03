"""Turn raw session rows into one row per rider per race, with pre-race features only.

Every feature is computed from information available before the Sunday race starts:
qualifying (and the Saturday sprint from 2023 on), plus results from earlier races.
Rolling stats use .shift(1) so a race never sees its own result.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DNF_POS = 25  # finishing position assigned to non-classified riders in form averages


def grid_positions(d):
    """Starting position from qualifying. Q1/Q2 knockout from 2013, single session before."""
    rows = []
    for ev, g in d[d.session_type.isin(["Q", "QP"])].groupby("event_id"):
        q2 = g[(g.session_type == "Q") & (g.session_number == 2)]
        q1 = g[(g.session_type == "Q") & (g.session_number == 1)]
        if len(q2):
            grid = dict(zip(q2.rider_id, q2.position))
            for rid, pos in zip(q1.rider_id, q1.position):
                if rid not in grid and pd.notna(pos):
                    grid[rid] = pos + 10  # Q1 P3 starts 13th
            laps = pd.concat([q1, q2]).groupby("rider_id").best_lap_s.min()
        else:
            qp = g[g.session_type == "QP"]
            grid = dict(zip(qp.rider_id, qp.position))
            laps = qp.groupby("rider_id").best_lap_s.min()
        pole = laps.min()
        for rid, pos in grid.items():
            rows.append({"event_id": ev, "rider_id": rid, "grid": pos,
                         "qual_gap_pct": 100 * (laps.get(rid, np.nan) / pole - 1)})
    return pd.DataFrame(rows)


def build():
    d = pd.read_csv(ROOT / "data" / "sessions.csv")

    # Official race result: for red-flagged two-part races keep the last part.
    rac = d[d.session_type == "RAC"].copy()
    rac["session_number"] = rac.session_number.fillna(1)
    last = rac.groupby("event_id").session_number.transform("max")
    rac = rac[rac.session_number == last].drop_duplicates(["event_id", "rider_id"])
    rac = rac[~rac.status.isin(["NOTSTARTED", "WILLNOTSTART", "NOTONRESTARTGRID"])]

    df = rac[["year", "event_id", "event", "circuit", "date", "rider_id", "rider",
              "team", "constructor", "position", "points", "status"]].copy()
    df["date"] = pd.to_datetime(df.date)
    df["points"] = df.points.fillna(0)
    df["finished"] = df.position.notna().astype(int)
    df["podium"] = (df.position <= 3).astype(int)
    df["win"] = (df.position == 1).astype(int)
    df["pos_filled"] = df.position.fillna(DNF_POS)

    df = df.merge(grid_positions(d), on=["event_id", "rider_id"], how="left")

    spr = d[d.session_type == "SPR"][["event_id", "rider_id", "position", "points"]]
    spr = spr.rename(columns={"position": "sprint_pos", "points": "sprint_points"})
    df = df.merge(spr.drop_duplicates(["event_id", "rider_id"]), on=["event_id", "rider_id"], how="left")
    df["sprint_points"] = df.sprint_points.fillna(0)

    df = df.sort_values(["date", "event_id", "grid"]).reset_index(drop=True)
    order = df[["event_id", "date"]].drop_duplicates().sort_values("date")
    df["race_idx"] = df.event_id.map(dict(zip(order.event_id, range(len(order)))))
    df["round"] = df.groupby("year").race_idx.rank(method="dense").astype(int)

    # Rider form: rolling over the rider's previous races.
    g = df.groupby("rider_id")
    prev = lambda col, w, f="mean": g[col].transform(lambda s: getattr(s.shift(1).rolling(w, min_periods=1), f)())
    df["form_pos_5"] = prev("pos_filled", 5)
    df["form_podium_5"] = prev("podium", 5)
    df["form_podium_15"] = prev("podium", 15)
    df["form_win_10"] = prev("win", 10)
    df["dnf_rate_10"] = 1 - prev("finished", 10)
    df["form_grid_5"] = prev("grid", 5)
    df["career_starts"] = g.cumcount()
    df["career_podiums"] = g.podium.transform(lambda s: s.shift(1).fillna(0).cumsum())
    df["last_pos"] = g.pos_filled.shift(1)

    # Championship standing before this race (race + sprint points so far this season).
    df["_weekend_pts"] = df.points + df.sprint_points
    df["season_pts_before"] = (
        df.groupby(["year", "rider_id"])._weekend_pts.transform(lambda s: s.shift(1).fillna(0).cumsum())
        + df.sprint_points  # this weekend's Saturday sprint is already done by Sunday
    )
    df = df.drop(columns="_weekend_pts")
    leader = df.groupby("event_id").season_pts_before.transform("max")
    df["pts_gap_to_leader"] = leader - df.season_pts_before
    df["champ_rank"] = df.groupby("event_id").season_pts_before.rank(ascending=False, method="min")

    # Team / constructor pace: how the manufacturer's best bike has been doing lately.
    ev = df.groupby(["constructor", "race_idx"]).agg(
        c_best_pos=("pos_filled", "min"), c_podiums=("podium", "sum"),
        c_best_grid=("grid", "min"), c_qual_gap=("qual_gap_pct", "median")).reset_index()
    ev = ev.sort_values("race_idx")
    cg = ev.groupby("constructor")
    for col, w in [("c_best_pos", 5), ("c_podiums", 10), ("c_best_grid", 5)]:
        ev[f"{col}_roll"] = cg[col].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
    df = df.merge(ev[["constructor", "race_idx", "c_best_pos_roll", "c_podiums_roll", "c_best_grid_roll", "c_qual_gap"]],
                  on=["constructor", "race_idx"], how="left")
    df = df.rename(columns={"c_qual_gap": "constructor_qual_gap_today"})

    # Teammate comparison this weekend.
    team_best_grid = df.groupby(["event_id", "team"]).grid.transform("min")
    df["beat_teammate_quali"] = (df.grid == team_best_grid).astype(int)

    # Circuit history: rider's previous results at this track.
    df = df.sort_values(["date", "grid"]).reset_index(drop=True)
    gc = df.groupby(["rider_id", "circuit"])
    df["track_avg_pos"] = gc.pos_filled.transform(lambda s: s.shift(1).expanding().mean())
    df["track_podiums"] = gc.podium.transform(lambda s: s.shift(1).fillna(0).cumsum())

    # Relative-to-field features: a podium is a race against 20 others, not an absolute bar.
    by_race = df.groupby("event_id")
    df["form_rank"] = by_race.form_pos_5.rank(method="min")
    df["podium_form_rank"] = by_race.form_podium_15.rank(ascending=False, method="min")
    df["bike_rank"] = by_race.c_best_pos_roll.rank(method="dense")
    df["grid_x_form"] = df.grid * df.form_rank  # small only when both qualifying and form are strong

    df["field_size"] = df.groupby("event_id").rider_id.transform("count")
    df["grid_pct"] = df.grid / df.field_size
    df["front_row"] = (df.grid <= 3).astype(int)

    out = ROOT / "data" / "features.csv"
    df.to_csv(out, index=False)
    print(f"{len(df):,} rider-races, {df.event_id.nunique()} races, {df.year.min()}-{df.year.max()} -> {out}")
    return df


FEATURES = [
    "grid", "grid_pct", "front_row", "qual_gap_pct", "sprint_pos", "sprint_points",
    "form_pos_5", "form_podium_5", "form_podium_15", "form_win_10", "dnf_rate_10", "form_grid_5",
    "last_pos", "career_starts", "career_podiums",
    "season_pts_before", "pts_gap_to_leader", "champ_rank", "round",
    "c_best_pos_roll", "c_podiums_roll", "c_best_grid_roll", "constructor_qual_gap_today",
    "beat_teammate_quali", "track_avg_pos", "track_podiums", "field_size",
    "form_rank", "podium_form_rank", "bike_rank", "grid_x_form",
]

if __name__ == "__main__":
    build()
