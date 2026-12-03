# MotoGP Podium Predictor

Who finishes on the podium on Sunday, and who takes the title? A gradient boosting classifier trained on 25 seasons of MotoGP premier-class results (2002–2026), using only what is known before the lights go out: qualifying, the Saturday sprint, recent form and how fast each manufacturer's bike has been lately. On top of it sits a **championship simulator** that plays out the rest of a season 20,000 times to estimate each rider's title odds ([jump to it](#championship-predictor)).

**Interactive dashboard:** [`docs/index.html`](docs/index.html). Browse any race from 2009 to 2026 with the model's podium call next to the real result, replay the 2025 and 2026 title fights round by round, and see how each season scored. [How to open it](#dashboard).

![Season-by-season validation](reports/season_validation.png)

## Results

Every season from 2009 to 2026 was predicted by a model trained **only on earlier seasons** (walk-forward validation, 332 races). For each race, the model's three highest-probability riders are its podium call.

| Method | Podium spots called | Exact podium | Winner called | ROC AUC |
|---|---|---|---|---|
| **Gradient boosting (this project)** | **62.9%** | **18.7%** | **41.3%** | 0.921 |
| Logistic regression, same features | 62.9% | 20.5% | 41.0% | 0.923 |
| Baseline: top 3 on the grid | 59.1% | 13.3% | 40.1% | 0.897 |
| Baseline: top 3 in the championship | 55.4% | 13.6% | 31.9% | — |

What this shows:

- **Qualifying matters most, but it isn't the whole story.** Starting position alone calls 59% of podium spots. Adding form and bike pace lifts that to 63% and gets the exact podium about 40% more often.
- **The probabilities can be trusted.** On the [calibration plot](reports/calibration.png) the model's predictions sit on the diagonal: riders given a 40% chance reached the podium about 40% of the time.
- **Gradient boosting and logistic regression tie.** With only around 1,000 podiums to learn from, there aren't enough complex interactions for trees to beat a linear model by much. Hyperparameter tuning (`src/tune.py`, run on 2009–2015 only) picked depth-2 trees, which points the same way.
- **The hardest season was 2020.** COVID meant back-to-back races at the same tracks, Marc Márquez was injured and nine different riders won. Every method dropped, and the model fell below the grid baseline. Hard seasons like that are why the validation runs season by season rather than as one random split.

### What drives the prediction

![Feature importance](reports/feature_importance.png)

Permutation importance on the last three seasons, held out: grid position, podium rate over the last 15 races, and a grid × form interaction do most of the work. Manufacturer pace and the gap to pole come next.

### Example: 2026 Valencia GP (not seen in training)

| Rider | Bike | Grid | P(podium) | Actual |
|---|---|---|---|---|
| Marco Bezzecchi | Aprilia | 1 | 81% | 4th |
| Marc Márquez | Ducati | 2 | 70% | 2nd |
| Raúl Fernández | Aprilia | 3 | 48% | **1st** |
| Jorge Martín | Aprilia | 5 | 47% | 5th |

Two of three called, and the pole-sitter missed the podium, which is part of why racing is fun to watch.

## Championship predictor

![Title odds replayed round by round](reports/title_race.png)

`src/champion.py` answers a different question: given the standings after round *k*, how likely is each rider to be champion?

1. **Score future races without qualifying.** A second version of the model is trained without the grid and sprint features, because those don't exist yet for future rounds. It scores every rider at every remaining track from their form, their bike's recent pace and their history at that circuit, all frozen at round *k*.
2. **Turn scores into finishing orders.** This uses a [Plackett–Luce](https://en.wikipedia.org/wiki/Discrete_choice#Plackett%E2%80%93Luce_model) model: P1 is drawn in proportion to exp(β · score), then P2 from the riders left, and so on. In code, that's "add random Gumbel noise to the scores and sort". The parameter β controls how predictable races are. It is fitted by maximum likelihood on real finishing orders from earlier seasons and comes out around 0.25 every year, so races are fairly chaotic.
3. **Award real points and repeat.** Every simulated race (25–20–16…) and sprint (12–9–7…, from 2023) awards points on top of each rider's real points so far. Across 20,000 simulated seasons, the share each rider wins is their title probability.

**Backtest (2009–2026; each season uses a model and β fitted only on earlier seasons):**

| Checkpoint | Model's favourite became champion | Points leader became champion | Avg. probability on real champion | Log loss: model | Log loss: points + equal pace |
|---|---|---|---|---|---|
| 25% of season | **61%** | 50% | 43% | **1.48** | 1.64 |
| 50% of season | 72% | **78%** | 65% | **0.91** | 0.97 |
| 75% of season | 83% | 83% | 81% | **0.29** | 0.31 |

![Title backtest](reports/title_backtest.png)

- **Early in the season the model adds the most.** After a quarter of the races, it picks the eventual champion 61% of the time, against 50% for "whoever leads now". By then the points table hasn't separated the riders much, and form and bike pace tell you more.
- **On log loss it beats the baseline at every checkpoint.** The baseline keeps the real points so far but gives every rider equal pace for the rest of the season, so this is a fair test of whether rider and bike strength add anything beyond the table.
- **The misses are memorable seasons.** In 2015 it backed Rossi over Lorenzo. In 2020 Joan Mir won without a race win until late in the season. In 2022 Bagnaia came back from 91 points down, and the model gave him under 1% at halfway.
- **2026 replay:** Bezzecchi was the early favourite (73% after round 5). Martín led after round 15 (59%). Márquez came back from an injury absence in rounds 5–6 and was above 95% from round 18 on.

Limitations: form is frozen at the cut-off rather than evolving during the simulation, so late-season surges are under-predicted. Absent regulars are assumed to return. Future injuries, crashes and team orders only appear as general randomness.

## Features

All features use only information from before the race starts. Rolling windows are shifted so a race never sees its own result.

| Group | Features |
|---|---|
| Qualifying | grid slot, grid as a fraction of the field, front row, gap to pole lap (%) |
| Sprint (2023+) | sprint finishing position and points (the sprint runs the day before) |
| Rider form | average finish over the last 5 races, podium rate over the last 5 and 15, win rate over the last 10, DNF rate, average grid over the last 5, career starts and podiums |
| Championship | points before the race, gap to the leader, standings rank, round number |
| Team / bike pace | the manufacturer's best finish (rolling 5) and podiums (rolling 10), best grid, median qualifying gap this weekend, whether the rider out-qualified their teammate |
| Track history | the rider's average finish and podium count at this circuit |
| Field context | form rank, bike rank and grid × form within this race, field size |

## Data

All data comes from the public results API behind motogp.com (`api.motogp.pulselive.com/motogp/v1/results`). `src/scrape.py` pulls every premier-class race, qualifying and sprint session and caches the raw JSON.

- 448 races and 9,473 rider-race rows, 2002–2026.
- The API only has qualifying data from 2005 onwards. The 2002–2004 results are used to warm up the form features, and training starts in 2005.
- For races stopped by a red flag and restarted, the final part is used as the official result.

## The 850cc question

From **2027** the premier class drops from **1000cc to 850cc**: the maximum bore goes from 81mm to 75mm, aero is reduced, ride-height devices are banned and the fuel tank shrinks from 22 to 20 litres. All of this was set by the FIM Grand Prix Commission in May 2024 ([MotoGP.com](https://www.motogp.com/en/news/2024/05/06/welcome-to-the-future-of-motogp-new-bikes-in-2027/497238)).

This model has been through rule changes before. The class went from 990cc to 800cc in 2007 and back to 1000cc in 2012, switched to Michelin tyres and a spec ECU in 2016, and added sprints in 2023. The 2012 and 2016 changes are inside the validation window, and accuracy didn't collapse after either. That's because rider skill and qualifying carry over. Manufacturer pace is the part that could reset in 2027, since the rolling bike features take about five races to catch up.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd src
../.venv/bin/python scrape.py --from-year 2002 --to-year 2026   # ~5 min the first time, cached after
../.venv/bin/python features.py
../.venv/bin/python train.py      # walk-forward validation, charts, final model -> models/
../.venv/bin/python champion.py   # title simulator: backtest + 2025/2026 replays (~40 s)
../.venv/bin/python export_dashboard.py   # bundle results into docs/data.js for the dashboard
```

## Dashboard

`docs/` is a static page with no build step and no dependencies. To view it locally, serve the folder:

```bash
python3 -m http.server 8000 --directory docs
```

Then open http://localhost:8000. Opening `index.html` directly from Finder works in most browsers too.

To publish it, turn on **GitHub Pages** for this repo (Settings → Pages → Deploy from a branch → `main` / `docs`). It will be live at `https://sgtandi.github.io/motogp2027/`.

## Files

```
src/scrape.py      download results from the MotoGP API
src/features.py    build pre-race features per rider per race
src/train.py       walk-forward validation, baselines, charts, final model
src/tune.py        hyperparameter search on early seasons only
src/champion.py    Monte Carlo championship simulator + backtest
src/export_dashboard.py  bundle results into docs/data.js
docs/              interactive dashboard (static HTML, GitHub Pages ready)
reports/           metrics per season, out-of-sample predictions, charts
models/            final model trained on 2005–2026
```

## Ideas for next steps

- **Let form evolve during the simulation:** update each rider's form after every simulated race, so a mid-season hot streak can carry forward.
- **Ranking objective:** a podium is a ranking problem, so a learning-to-rank model (e.g. LightGBM's `lambdarank`) could beat independent per-rider classification.
- **Weather and tyres:** wet races cause most upsets, and that data isn't in this API.
