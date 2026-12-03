"""Train a gradient boosting podium classifier and validate it season by season.

Validation is walk-forward: to score season Y, train only on seasons before Y.
That mirrors real use (you never get to train on the future) and shows whether
the model holds up across rule changes, e.g. 990cc -> 800cc (2007) -> 1000cc (2012).
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=RuntimeWarning)  # spurious matmul overflow noise from macOS Accelerate
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIRST_TRAIN_YEAR = 2005  # first season with qualifying data in the API
FIRST_TEST_YEAR = 2009   # need a few seasons of history before the first test


def gbm():
    # Chosen by tune.py on 2009-2015 only. Shallow trees: ~1k podiums is not much data.
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=150, max_depth=2, min_samples_leaf=100,
        l2_regularization=1.0, early_stopping=False, random_state=0)


def logreg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))


def race_metrics(df, score_col):
    """Per race: take the 3 highest-scored riders as the predicted podium."""
    hits, exact, winner = [], [], []
    for _, g in df.groupby("event_id"):
        top3 = g.nlargest(3, score_col)
        hits.append(top3.podium.sum() / 3)
        exact.append(top3.podium.sum() == 3)
        winner.append(g.loc[g[score_col].idxmax(), "win"])
    return {"podium_hit_rate": np.mean(hits), "exact_podium": np.mean(exact), "winner_hit": np.mean(winner)}


def main():
    REPORTS.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "features.csv", parse_dates=["date"])
    df = df[df.year >= FIRST_TRAIN_YEAR].reset_index(drop=True)
    df["grid_score"] = -df.grid.fillna(99)          # baseline 1: qualifying order
    df["standings_score"] = -df.champ_rank           # baseline 2: championship order

    preds, rows = [], []
    for year in range(FIRST_TEST_YEAR, df.year.max() + 1):
        train, test = df[df.year < year], df[df.year == year].copy()
        m = gbm().fit(train[FEATURES], train.podium)
        lr = logreg().fit(train[FEATURES], train.podium)
        test["p_gbm"] = m.predict_proba(test[FEATURES])[:, 1]
        test["p_lr"] = lr.predict_proba(test[FEATURES])[:, 1]
        preds.append(test)
        row = {"season": year, "races": test.event_id.nunique(),
               "auc": roc_auc_score(test.podium, test.p_gbm),
               "log_loss": log_loss(test.podium, test.p_gbm),
               "auc_logreg": roc_auc_score(test.podium, test.p_lr)}
        for name, col in [("gbm", "p_gbm"), ("logreg", "p_lr"), ("grid", "grid_score"), ("standings", "standings_score")]:
            for k, v in race_metrics(test, col).items():
                row[f"{name}_{k}"] = v
        rows.append(row)
        print(f"{year}: AUC {row['auc']:.3f} | podium hits  GBM {row['gbm_podium_hit_rate']:.0%}"
              f"  grid {row['grid_podium_hit_rate']:.0%}  standings {row['standings_podium_hit_rate']:.0%}")

    seasons = pd.DataFrame(rows)
    seasons.to_csv(REPORTS / "season_metrics.csv", index=False)
    oos = pd.concat(preds)
    oos.to_csv(REPORTS / "out_of_sample_predictions.csv", index=False)

    summary = {
        "test_seasons": f"{FIRST_TEST_YEAR}-{df.year.max()}",
        "races_scored": int(oos.event_id.nunique()),
        "auc_gbm": roc_auc_score(oos.podium, oos.p_gbm),
        "auc_logreg": roc_auc_score(oos.podium, oos.p_lr),
        "auc_grid_only": roc_auc_score(oos.podium, oos.grid_score),
        "brier_gbm": brier_score_loss(oos.podium, oos.p_gbm),
        "log_loss_gbm": log_loss(oos.podium, oos.p_gbm),
    }
    for name, col in [("gbm", "p_gbm"), ("logreg", "p_lr"), ("grid", "grid_score"), ("standings", "standings_score")]:
        summary.update({f"{name}_{k}": v for k, v in race_metrics(oos, col).items()})
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # Final model on every season, plus permutation importance on the last 3 seasons held out.
    last = df.year.max()
    hold = df[df.year > last - 3]
    m = gbm().fit(df[df.year <= last - 3][FEATURES], df[df.year <= last - 3].podium)
    imp = permutation_importance(m, hold[FEATURES], hold.podium, scoring="roc_auc", n_repeats=10, random_state=0)
    importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values()
    importance.to_csv(REPORTS / "feature_importance.csv", header=["auc_drop"])
    final = gbm().fit(df[FEATURES], df.podium)
    joblib.dump({"model": final, "features": FEATURES}, ROOT / "models" / "podium_gbm.joblib")

    plot(seasons, oos, importance)


def plot(seasons, oos, importance):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(seasons.season, seasons.gbm_podium_hit_rate * 100, "o-", color="#c8102e", lw=2.2, label="Gradient boosting")
    ax.plot(seasons.season, seasons.grid_podium_hit_rate * 100, "s--", color="#555", lw=1.4, label="Baseline: top 3 on grid")
    ax.plot(seasons.season, seasons.standings_podium_hit_rate * 100, "^:", color="#999", lw=1.4, label="Baseline: top 3 in standings")
    for yr, label in [(2012, "back to 1000cc"), (2016, "Michelin + spec ECU"), (2023, "sprints added")]:
        if yr in set(seasons.season):
            ax.axvline(yr, color="#ddd", lw=1, zorder=0)
            ax.text(yr + 0.15, 97, label, fontsize=8, color="#888", va="top")
    ax.set_ylabel("Podium places correctly called (%)")
    ax.set_title("Walk-forward validation: each season predicted using only earlier seasons")
    ax.set_ylim(20, 100)
    ax.set_xticks(seasons.season[::2])
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(REPORTS / "season_validation.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 6.5))
    importance.plot.barh(ax=ax, color=["#c8102e" if v == importance.max() else "#888" for v in importance])
    ax.set_xlabel("Drop in ROC AUC when the feature is shuffled")
    ax.set_title("Permutation importance (held-out last 3 seasons)")
    fig.tight_layout()
    fig.savefig(REPORTS / "feature_importance.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5, 5))
    frac, mean = calibration_curve(oos.podium, oos.p_gbm, n_bins=10, strategy="quantile")
    ax.plot([0, 1], [0, 1], color="#ccc", lw=1)
    ax.plot(mean, frac, "o-", color="#c8102e")
    ax.set_xlabel("Predicted podium probability")
    ax.set_ylabel("Actual podium rate")
    ax.set_title("Calibration (out-of-sample)")
    fig.tight_layout()
    fig.savefig(REPORTS / "calibration.png", dpi=150)


if __name__ == "__main__":
    main()
