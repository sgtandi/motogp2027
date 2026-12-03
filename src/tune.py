"""Small grid search for the GBM, scored walk-forward on 2009-2015 only (later seasons stay untouched)."""
import itertools, warnings
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from features import FEATURES
from train import ROOT, race_metrics
warnings.filterwarnings("ignore")

df = pd.read_csv(ROOT / "data" / "features.csv")
df = df[df.year >= 2005]
grid = {"learning_rate": [0.02, 0.05], "max_depth": [2, 3, 4], "min_samples_leaf": [40, 100], "max_iter": [150, 400]}
res = []
for vals in itertools.product(*grid.values()):
    p = dict(zip(grid, vals))
    oos = []
    for y in range(2009, 2016):
        tr, te = df[df.year < y], df[df.year == y].copy()
        m = HistGradientBoostingClassifier(l2_regularization=1.0, early_stopping=False, random_state=0, **p).fit(tr[FEATURES], tr.podium)
        te["p"] = m.predict_proba(te[FEATURES])[:, 1]; oos.append(te)
    o = pd.concat(oos)
    res.append({**p, "log_loss": log_loss(o.podium, o.p), "hit": race_metrics(o, "p")["podium_hit_rate"]})
print(pd.DataFrame(res).sort_values("log_loss").head(8).to_string())
