# Openings, Ratings, and Time Controls in Online Chess (CSE 163 Final Project)

Aiden Hong, Felix Wang, Yejin Seo

This repository contains the code for our report. It answers three questions:

1. **RQ1:** Among evenly matched players, do some openings give White or Black a higher win rate, and does this differ between Beginner and Expert games? (Lichess)
2. **RQ2:** How often does the higher-rated player win, and are upsets more common in bullet, blitz, or rapid games? (Lichess)
3. **RQ3:** Does adding opening information improve winner prediction beyond player ratings? (Kaggle)

Every figure in the report is made by the code below.

## 1. Download the data

The data is not stored in this repo. Download two files and put them in a folder named `data/` in the repo root:

| File | Where to get it | Save it as |
|---|---|---|
| Kaggle chess games | [kaggle.com/datasets/datasnaek/chess](https://www.kaggle.com/datasets/datasnaek/chess) (download and unzip; keep `games.csv`) | `data/games.csv` |
| Lichess October 2014 rated games | [database.lichess.org](https://database.lichess.org/#standard_games), file `lichess_db_standard_rated_2014-10.pgn.zst` | `data/lichess_db_standard_rated_2014-10.pgn.zst` |

Do **not** unzip the `.zst` file; the loader reads it directly. The `data/` folder is git-ignored.

## 2. Install

Python 3 is required. From the repo root:

```
pip install -r requirements.txt
```

## 3. Run the project (in this order, from the repo root)

**Step 1. Clean the data.** This reads the first 200,000 Lichess games and saves `data/lichess_clean.parquet`, which RQ1 and RQ2 use. It takes a few minutes.

```
python eda.py --lichess data/lichess_db_standard_rated_2014-10.pgn.zst --max-games 200000
python eda.py --kaggle data/games.csv
```

You should see "Sanity checks: all passed" for each dataset.

**Step 2. RQ1 (openings, Lichess).**

```
python rq1_openings.py
```

**Step 3. RQ2 (time controls and upsets, Lichess).**

```
python rq2_time_control.py
```

**Step 4. RQ3 (winner prediction, Kaggle).** Run these in order. `rq3_models.py` takes about 2-3 minutes.

```
python rq3_eda.py
python rq3_residuals.py
python rq3_models.py
```

`python rq3_split.py` and `python rq3_features.py` can also be run on their own; they print the split sizes and feature-set shapes reported in the Method section.

**Step 5. Tests and style check.**

```
python test_data_loader.py
python test_eda_utils.py
python test_eda_and_checks.py
python test_stats_utils.py
python test_rq1_openings.py
python test_rq2_time_control.py
python test_rq3_eda.py
python test_rq3_split.py
python test_rq3_features.py
python test_rq3_models.py
python test_rq3_residuals.py
flake8 *.py
```

Each test file prints "passed: <test name>" for every test, or "All ... tests passed" for the RQ3 split, feature, model and residual tests. `flake8` prints nothing when every file passes.

## 4. Expected outputs

| Script | Output | Report |
|---|---|---|
| `rq1_openings.py` | Printed RQ1 results; `figures/rq1_win_rate_by_group.png` (Figure 1), `figures/rq1_forest.png` (Figure 4), plus `figures/rq1_games_per_group.png` and `figures/rq1_top_openings.png` | Figures 1 and 4 |
| `rq2_time_control.py` | Printed RQ2 results; `figures/rq2_lichess_rating_gap_histogram.png` (Figure 2), `figures/rq2_lichess_upset_rate_by_gap.png` (Figure 5), `figures/rq2_lichess_upset_differences.png` (Figure 6); result tables in `results/rq2_lichess_*.csv` | Figures 2, 5 and 6 |
| `rq3_eda.py` | In `figures/rq3/`: `game_outcomes.png`, `white_win_rate_by_rating_gap.png`, `win_rate_by_rating_gap.csv`, `rating_summary.csv`, `opening_family_counts.csv`, `time_control_counts.csv` | RQ3 EDA numbers |
| `rq3_residuals.py` | `figures/rq3/residual_by_opening.png` and `residual_by_opening.csv` | Figure 3 |
| `rq3_models.py` | In `figures/rq3/`: `accuracy_ci.png`, `model_results.csv`, `mcnemar.csv`, `feature_importance.csv` | Figure 7, Table 1 |

## 5. Files

**Shared code**

| File | Description |
|---|---|
| `data_loader.py` | Streams and cleans the Lichess PGN, loads the Kaggle CSV, and converts both into one shared format; also normalizes opening names into families. |
| `eda.py` | Runs the loaders and summaries, checks the cleaned data, and saves `data/lichess_clean.parquet`. |
| `eda_utils.py` | `summarize()`: size, missing data, numeric summaries and value counts for one dataset. |
| `stats_utils.py` | Shared statistics: Wilson and Newcombe confidence intervals, Holm correction, and limiting each player to a few games. |
| `check_assumptions.py` | Optional setup check: prints real rows to confirm the loader's assumptions about each file. |
| `kaggle_plots.py` | Kaggle charts used by `rq3_eda.py`: game outcomes and White's win rate by rating difference with Wilson CIs. |

**Analysis**

| File | Description |
|---|---|
| `rq1_openings.py` | RQ1: White win rate per opening and rating group, binomial and chi-square tests with Holm correction, Beginner vs Expert comparison, repeated-player check, figures. |
| `rq2_time_control.py` | RQ2: upset rates by time control and rating-gap bin, chi-square tests, Newcombe CIs, equivalence tests (TOST), robustness checks, figures and tables. |
| `rq3_eda.py` | RQ3 EDA: Kaggle summaries, outcome counts, and White's win rate by rating difference (decisive games). |
| `rq3_split.py` | RQ3: player-disjoint train/test split (35% of players in test); no player appears in both sets. |
| `rq3_features.py` | RQ3: builds the ratings-only and ratings + opening feature sets; rare openings are pooled into "Other" using training counts only. |
| `rq3_residuals.py` | RQ3 EDA: checks whether openings explain results beyond a ratings-only model (mean residual per opening family with CIs and Holm correction). |
| `rq3_models.py` | RQ3: trains and tunes logistic regression, a decision tree and a random forest; reports accuracy and F1 with bootstrap CIs, exact McNemar tests with Holm correction, feature importance, and a random-split comparison. |

**Tests** (each uses small hand-made data where the answer is known)

| File | Description |
|---|---|
| `test_data_loader.py` | Time-control parsing and boundaries, opening-name rules, PGN header reading, and Lichess and Kaggle cleaning. |
| `test_eda_utils.py` | Missing-data report, numeric and categorical summaries, and `summarize()` shape. |
| `test_eda_and_checks.py` | Drop rate and sanity checks in `eda.py`, the Kaggle time-unit and Lichess tag checks in `check_assumptions.py`, and `load_both()`. |
| `test_stats_utils.py` | Wilson and Newcombe intervals, Holm correction, and the per-player cap. |
| `test_rq1_openings.py` | RQ1 rating-group boundaries, filters, draw rates, win rates and ranking, minimum-games checks, chi-square and expected counts, Beginner vs Expert comparison, and repeated-player checks. |
| `test_rq2_time_control.py` | RQ2 filters, labels and gap bins, upset rates and chi-square tests, Cramér's V, equivalence tests (TOST), Elo expectation, repeated-player checks, and saved figures. |
| `test_rq3_eda.py` | RQ3 EDA summaries, saved figures, and Wilson CI columns. |
| `test_rq3_split.py` | No player in both train and test; mixed games are dropped; the split is reproducible. |
| `test_rq3_features.py` | Labels, rejected draws, and opening pooling that uses training counts only. |
| `test_rq3_models.py` | McNemar counts and p-values, bootstrap CIs, and a model that should be nearly perfect. |
| `test_rq3_residuals.py` | Residual means and CIs against hand calculations. |

## Notes

- The Lichess sample is the first 200,000 games of the October 2014 file, so it covers only the start of that month.
- RQ3 uses the Kaggle data, which is almost all rapid, so its results describe a different player pool from RQ1 and RQ2.
- All random steps use a fixed seed, so rerunning gives the same numbers as the report.
