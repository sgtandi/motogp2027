"""Championship predictor: simulate the rest of a season thousands of times.

How it works
1. A "pre-weekend" version of the podium model scores each rider for each remaining
   race. It uses no qualifying or sprint data, because those don't exist yet for
   future rounds. It only uses form, bike pace and track history as of today.
2. Scores become finishing orders through a Plackett-Luce model: the race is filled
   from P1 down, each slot picked with probability proportional to exp(beta * score).
   Sampling it is just "add Gumbel noise and sort". beta (how predictable races are)
   is fitted by maximum likelihood on real finishing orders from earlier seasons.
3. Each simulated race and sprint awards real MotoGP points. Whoever tops the table
   at the end of a simulated season is that simulation's champion.

Validation is walk-forward like train.py: title odds for season Y use a model and
beta fitted only on seasons before Y.
"""
import warnings
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy.special import logit, logsumexp

from train import gbm

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=RuntimeWarning)
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
N_SIMS = 20_000
RACE_PTS = np.array([25, 20, 16, 13, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1])
SPRINT_PTS = np.array([12, 9, 7, 6, 5, 4, 3, 2, 1])
FIRST_SPRINT_YEAR = 2023

PRE_FEATURES = [
    "form_pos_5", "form_podium_5", "form_podium_15", "form_win_10", "dnf_rate_10", "form_grid_5",
    "last_pos", "career_starts", "career_podiums",
    "c_best_pos_roll", "c_podiums_roll", "c_best_grid_roll",
    "track_avg_pos", "track_podiums", "form_rank", "podium_form_rank", "bike_rank", "field_size",
]


def load():
    df = pd.read_csv(ROOT / "data" / "features.csv", parse_dates=["date"])
    df["weekend_pts"] = df.points + df.sprint_points
    return df


# ---------- 1. Rider state frozen at a cut-off, projected onto future tracks ----------

def rider_state(df, season, cutoff_round):
    """Each entrant's form and bike pace using only races up to and including cutoff_round.

    Entrants = riders on the cut-off grid, plus regulars sitting out injured (started at
    least half the rounds so far and one of the last four), who are assumed to return.
    One-off wildcards are left out.
    """
    so_far = df[(df.year == season) & (df["round"] <= cutoff_round)]
    cut_idx = so_far.race_idx.max()
    starts = so_far.groupby("rider_id")["round"].agg(["count", "max"])
    regular = starts[(starts["count"] >= cutoff_round / 2) & (starts["max"] > cutoff_round - 4)].index
    on_grid = so_far[so_far["round"] == cutoff_round].rider_id
    entrants = set(on_grid) | set(regular)
    cut = so_far[so_far.rider_id.isin(entrants)].sort_values("race_idx").groupby("rider_id").tail(1)
    hist = df[df.race_idx <= cut_idx].sort_values("race_idx")

    bike = hist.groupby(["constructor", "race_idx"]).agg(
        best_pos=("pos_filled", "min"), podiums=("podium", "sum"), best_grid=("grid", "min")).reset_index()

    rows = []
    for r in cut.itertuples():
        h = hist[hist.rider_id == r.rider_id]
        b = bike[bike.constructor == r.constructor]
        rows.append({
            "rider_id": r.rider_id, "rider": r.rider, "constructor": r.constructor,
            "form_pos_5": h.pos_filled.tail(5).mean(), "form_podium_5": h.podium.tail(5).mean(),
            "form_podium_15": h.podium.tail(15).mean(), "form_win_10": h.win.tail(10).mean(),
            "dnf_rate_10": 1 - h.finished.tail(10).mean(), "form_grid_5": h.grid.tail(5).mean(),
            "last_pos": h.pos_filled.iloc[-1], "career_starts": len(h), "career_podiums": h.podium.sum(),
            "c_best_pos_roll": b.best_pos.tail(5).mean(), "c_podiums_roll": b.podiums.tail(10).mean(),
            "c_best_grid_roll": b.best_grid.tail(5).mean(),
        })
    st = pd.DataFrame(rows)
    st["form_rank"] = st.form_pos_5.rank(method="min")
    st["podium_form_rank"] = st.form_podium_15.rank(ascending=False, method="min")
    st["bike_rank"] = st.c_best_pos_roll.rank(method="dense")
    st["field_size"] = len(st)
    return st, hist


def future_rows(df, season, cutoff_round):
    """One row per entrant per remaining round, with track history at that round's circuit."""
    st, hist = rider_state(df, season, cutoff_round)
    cal = (df[(df.year == season) & (df["round"] > cutoff_round)]
           [["round", "circuit"]].drop_duplicates().sort_values("round"))
    out = []
    for rnd, circuit in cal.itertuples(index=False):
        t = hist[hist.circuit == circuit].groupby("rider_id").agg(
            track_avg_pos=("pos_filled", "mean"), track_podiums=("podium", "sum"))
        f = st.merge(t, left_on="rider_id", right_index=True, how="left")
        f["track_podiums"] = f.track_podiums.fillna(0)
        f["round"] = rnd
        out.append(f)
    return st, (pd.concat(out) if out else None)


# ---------- 2. Plackett-Luce: fit beta on real finishing orders ----------

def pl_loglik(df_pred, beta):
    """Log-likelihood of actual finishing orders (classified finishers, top-down)."""
    ll = 0.0
    for _, g in df_pred.groupby("event_id"):
        s = beta * logit(np.clip(g.p.values, 1e-4, 1 - 1e-4))
        pos = g.position.values
        alive = np.ones(len(g), bool)
        for i in np.argsort(np.where(np.isnan(pos), np.inf, pos)):
            if np.isnan(pos[i]):
                break
            ll += s[i] - logsumexp(s[alive])
            alive[i] = False
    return ll


BETAS = np.round(np.arange(0.05, 1.51, 0.025), 3)


def fit_betas(preds, test_years):
    """beta for season Y = argmax of the summed log-likelihood over seasons before Y."""
    ll = {y: np.array([pl_loglik(g, b) for b in BETAS]) for y, g in preds.groupby("year")}
    return {y: BETAS[np.argmax(sum(v for yy, v in ll.items() if yy < y))] for y in test_years}


# ---------- 3. Monte Carlo season simulation ----------

def simulate(df, model, beta, season, cutoff_round, n=N_SIMS, rng=None, equal=False):
    rng = rng or np.random.default_rng(0)
    st, fut = future_rows(df, season, cutoff_round)
    season_df = df[df.year == season]
    so_far = season_df[season_df["round"] <= cutoff_round].groupby(["rider_id", "rider"]).weekend_pts.sum()
    so_far = so_far.reset_index()

    # Riders with points but not on the cut-off grid (injured, replaced) keep their points.
    ids = list(st.rider_id) + [r for r in so_far.rider_id if r not in set(st.rider_id)]
    names = dict(zip(so_far.rider_id, so_far.rider)) | dict(zip(st.rider_id, st.rider))
    pts = np.tile(so_far.set_index("rider_id").weekend_pts.reindex(ids).fillna(0).values, (n, 1))

    if fut is not None:
        m = len(st)
        p = model.predict_proba(fut[PRE_FEATURES])[:, 1]
        scores = np.zeros_like(p) if equal else beta * logit(np.clip(p, 1e-4, 1 - 1e-4))
        scores = scores.reshape(-1, m)                      # (races, riders)
        race_tbl = np.zeros(m); race_tbl[:min(m, 15)] = RACE_PTS[:m]
        spr_tbl = np.zeros(m); spr_tbl[:min(m, 9)] = SPRINT_PTS[:m]
        sessions = [race_tbl] + ([spr_tbl] if season >= FIRST_SPRINT_YEAR else [])
        for tbl in sessions:
            for s in scores:
                noisy = s + rng.gumbel(size=(n, m))          # Gumbel-max = Plackett-Luce sample
                ranks = np.argsort(np.argsort(-noisy, axis=1), axis=1)
                pts[:, :m] += tbl[ranks]

    pts += rng.random(pts.shape) * 1e-3                       # random tiebreak
    champ = np.bincount(pts.argmax(1), minlength=len(ids)) / n
    return pd.DataFrame({"rider_id": ids, "rider": [names[i] for i in ids],
                         "points_now": so_far.set_index("rider_id").weekend_pts.reindex(ids).fillna(0).values,
                         "exp_points": pts.mean(0), "p_title": champ}).sort_values("p_title", ascending=False)


def champion_of(df, season):
    return df[df.year == season].groupby("rider").weekend_pts.sum().idxmax()


# ---------- Walk-forward driver ----------

def walk_forward_models(df, first=2007, last=None):
    """For each season, a pre-weekend model trained on earlier seasons, plus its out-of-sample predictions."""
    last = last or df.year.max()
    base = df[df.year >= 2005]
    models, preds = {}, []
    for y in range(first, last + 1):
        tr, te = base[base.year < y], base[base.year == y].copy()
        models[y] = gbm().fit(tr[PRE_FEATURES], tr.podium)
        te["p"] = models[y].predict_proba(te[PRE_FEATURES])[:, 1]
        preds.append(te)
    return models, pd.concat(preds)


def main():
    REPORTS.mkdir(exist_ok=True)
    df = load()
    models, preds = walk_forward_models(df)

    betas = fit_betas(preds, range(2009, df.year.max() + 1))
    print("beta per season:", betas)

    # Backtest: title odds after 25%, 50% and 75% of each season.
    rows = []
    for y in range(2009, df.year.max() + 1):
        n_rounds = df[df.year == y]["round"].max()
        champ = champion_of(df, y)
        for frac in (0.25, 0.5, 0.75):
            k = max(1, int(round(n_rounds * frac)))
            sim = simulate(df, models[y], betas[y], y, k)
            eq = simulate(df, models[y], betas[y], y, k, equal=True)
            leader = df[(df.year == y) & (df["round"] <= k)].groupby("rider").weekend_pts.sum().idxmax()
            p = sim.set_index("rider").p_title
            pe = eq.set_index("rider").p_title
            rows.append({"season": y, "checkpoint": frac, "after_round": k, "rounds": n_rounds,
                         "champion": champ, "model_favourite": sim.rider.iloc[0],
                         "p_champion_model": p.get(champ, 0.0), "p_champion_equal": pe.get(champ, 0.0),
                         "leader": leader})
        last = rows[-1]
        print(f"{y} ({champ}): P(champ) at 25/50/75% = "
              + " / ".join(f"{r['p_champion_model']:.0%}" for r in rows[-3:]) + f"  fav@75%: {last['model_favourite']}")

    bt = pd.DataFrame(rows)
    bt.to_csv(REPORTS / "title_backtest.csv", index=False)
    eps = 1e-3
    summary = bt.groupby("checkpoint")[bt.columns.drop("checkpoint")].apply(lambda g: pd.Series({
        "favourite_won": (g.model_favourite == g.champion).mean(),
        "leader_won": (g.leader == g.champion).mean(),
        "avg_p_champion": g.p_champion_model.mean(),
        "log_loss_model": -np.log(g.p_champion_model.clip(eps)).mean(),
        "log_loss_points_only": -np.log(g.p_champion_equal.clip(eps)).mean(),
    }))
    summary.to_csv(REPORTS / "title_backtest_summary.csv")
    print(summary.round(3))

    # Round-by-round replays of recent title fights.
    replays = {}
    for y in (df.year.max() - 1, df.year.max()):
        n_rounds = df[df.year == y]["round"].max()
        frames = []
        for k in range(1, n_rounds + 1):
            s = simulate(df, models[y], betas[y], y, k, n=10_000)
            s["after_round"] = k
            frames.append(s)
        replays[y] = pd.concat(frames)
        replays[y].to_csv(REPORTS / f"title_race_{y}.csv", index=False)

    plot(bt, summary, replays, df)


def plot(bt, summary, replays, df):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    palette = ["#c8102e", "#1f4e9c", "#e8a33d", "#2a9d8f", "#7b5ea7", "#888"]

    fig, axes = plt.subplots(1, len(replays), figsize=(12, 4.4), sharey=True)
    for ax, (y, rep) in zip(np.atleast_1d(axes), replays.items()):
        top = rep.groupby("rider").p_title.max().sort_values(ascending=False).head(5).index
        for c, rider in zip(palette, top):
            r = rep[rep.rider == rider].sort_values("after_round")
            ax.plot(r.after_round, r.p_title * 100, "-o", ms=3, lw=2, color=c, label=rider)
        ax.set_title(f"{y}: champion {champion_of(df, y)}")
        ax.set_xlabel("After round")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    np.atleast_1d(axes)[0].set_ylabel("Title probability (%)")
    fig.suptitle("Title odds, re-simulated after every round (model trained only on earlier seasons)")
    fig.tight_layout()
    fig.savefig(REPORTS / "title_race.png", dpi=150)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    for frac, c, mk in [(0.25, "#bbb", "^"), (0.5, "#777", "s"), (0.75, "#c8102e", "o")]:
        g = bt[bt.checkpoint == frac]
        ax.plot(g.season, g.p_champion_model * 100, marker=mk, color=c, lw=1.6,
                label=f"after {int(frac * 100)}% of the season")
    ax.set_ylabel("Probability given to the eventual champion (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(bt.season.unique()[::2])
    ax.set_title("Backtest: how much did the simulator back the real champion?")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(REPORTS / "title_backtest.png", dpi=150)


if __name__ == "__main__":
    main()
