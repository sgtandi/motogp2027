"""Bundle the model outputs in reports/ into docs/data.js for the dashboard.

Run after train.py and champion.py. The dashboard (docs/index.html) is a static page:
open it in a browser, or serve docs/ with GitHub Pages.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
OUT = ROOT / "docs" / "data.js"

FEATURE_LABELS = {
    "grid_pct": "Grid slot (share of field)", "form_podium_15": "Podium rate, last 15 races",
    "grid": "Grid slot", "grid_x_form": "Grid × form rank", "form_grid_5": "Avg grid, last 5",
    "c_best_pos_roll": "Bike's best finish, last 5", "qual_gap_pct": "Gap to pole lap",
    "season_pts_before": "Championship points", "track_avg_pos": "Avg finish at this track",
    "front_row": "Front row start", "track_podiums": "Podiums at this track",
    "sprint_pos": "Sprint finish", "dnf_rate_10": "DNF rate, last 10", "field_size": "Field size",
    "champ_rank": "Championship position", "pts_gap_to_leader": "Points behind leader",
    "c_best_grid_roll": "Bike's best grid, last 5", "form_win_10": "Win rate, last 10",
    "form_pos_5": "Avg finish, last 5", "last_pos": "Last race finish",
}


def clean(v):
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    return v


def records(df, cols):
    return [[clean(v) for v in row] for row in df[cols].itertuples(index=False)]


def main():
    summary = json.loads((REPORTS / "summary.json").read_text())

    seasons = pd.read_csv(REPORTS / "season_metrics.csv")
    season_cols = ["season", "races", "gbm_podium_hit_rate", "grid_podium_hit_rate",
                   "standings_podium_hit_rate", "gbm_exact_podium", "gbm_winner_hit", "auc"]

    oos = pd.read_csv(REPORTS / "out_of_sample_predictions.csv")
    races = []
    for (year, rnd), g in oos.groupby(["year", "round"]):
        g = g.sort_values("p_gbm", ascending=False)
        races.append({
            "year": int(year), "round": int(rnd), "event": g.event.iloc[0].title(),
            "circuit": g.circuit.iloc[0], "date": str(g.date.iloc[0])[:10],
            "riders": records(g, ["rider", "constructor", "grid", "sprint_pos", "p_gbm", "position", "status"]),
        })

    imp = pd.read_csv(REPORTS / "feature_importance.csv", index_col=0).auc_drop.sort_values(ascending=False)
    importance = [[FEATURE_LABELS.get(k, k), round(float(v), 5)] for k, v in imp.head(10).items()]

    bt = pd.read_csv(REPORTS / "title_backtest.csv")
    champions = bt.groupby("season").champion.first()

    title_races = {}
    for f in sorted(REPORTS.glob("title_race_*.csv")):
        t = pd.read_csv(f)
        year = int(f.stem.split("_")[-1])
        title_races[year] = {
            "champion": champions.get(year),
            "rounds": int(t.after_round.max()),
            "rows": records(t, ["after_round", "rider", "points_now", "exp_points", "p_title"]),
        }

    backtest = []
    for season, g in bt.groupby("season"):
        g = g.set_index("checkpoint")
        backtest.append({
            "season": int(season), "champion": g.champion.iloc[0],
            "p": [clean(g.p_champion_model.get(c)) for c in (0.25, 0.5, 0.75)],
            "favourite": [g.model_favourite.get(c) for c in (0.25, 0.5, 0.75)],
            "leader": [g.leader.get(c) for c in (0.25, 0.5, 0.75)],
        })
    bt_summary = pd.read_csv(REPORTS / "title_backtest_summary.csv").to_dict(orient="records")

    data = {
        "summary": summary, "seasons": records(seasons, season_cols), "races": races,
        "importance": importance, "titleRaces": title_races,
        "backtest": backtest, "backtestSummary": bt_summary,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("window.MOTOGP_DATA = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n")
    print(f"{len(races)} races, {len(title_races)} title replays -> {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
