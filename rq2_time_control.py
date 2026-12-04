"""RQ2 EDA: are upsets more common in bullet, blitz, or rapid games?

An upset is a game won by the lower-rated player. We only compare
games between players within 200 rating points, split into gap bins,
so a difference between time controls is not just a difference in how
evenly matched the players were.

    python rq2_time_control.py

Uses only the Lichess sample (data/lichess_clean.parquet, see README):
the Kaggle data has almost no bullet or blitz games, so it cannot be
used to compare time controls. Figures are saved to figures/ and
result tables to results/.

Part 3 additions (answering the EDA feedback):
- differences in upset rate between time controls with 95% CIs, and an
  equivalence test (TOST) with a +/- EQUIV_MARGIN margin, because a
  non-significant chi-square does not show that the rates are equal;
- Cramer's V as an effect size for each chi-square test;
- a repeated-player check: the tests are re-run on random subsamples
  where each player appears in at most k games;
- a decisive-games-only check (draws are counted as "not upset" in the
  main test) and the higher-rated player's score vs. the Elo expectation.
"""
import math
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, norm

import eda_utils as eu
import stats_utils as su
from stats_utils import wilson_ci

matplotlib.use("Agg")
sns.set_theme()   # same look as the RQ1 figures

TIME_CONTROLS = ["bullet", "blitz", "rapid"]
OUTCOMES = ["higher wins", "upset", "draw"]
GAP_BINS = [0, 50, 100, 200]
GAP_LABELS = ["1-50", "51-100", "101-200"]
MAX_GAP = 200
MIN_GAMES = 30
FIGURE_DIR = "figures"
RESULTS_DIR = "results"
# Largest upset-rate difference (as a proportion) we treat as
# practically negligible. Chosen before looking at the differences:
# the upset rate falls about 13-14 percentage points across the gap
# bins, so 2 points is small next to the effect of the rating gap.
EQUIV_MARGIN = 0.02
ALPHA = 0.05
PAIRS = [("bullet", "blitz"), ("bullet", "rapid"), ("blitz", "rapid")]
CAP_KS = (1, 5)
N_SEEDS = 200
LICHESS_PATH = "data/lichess_clean.parquet"


def filter_steps(df):
    """Apply the RQ2 filters one at a time.

    Returns (filtered DataFrame, list of (step, rows left) pairs) so the
    report can say how many games each filter removed.
    """
    steps = [("all games", len(df))]
    df = df[df["time_control"].isin(TIME_CONTROLS)]
    steps.append(("bullet/blitz/rapid only", len(df)))
    df = df[df["rating_gap"] > 0]
    steps.append(("ratings not equal", len(df)))
    df = df[df["rating_gap"] <= MAX_GAP]
    steps.append(("rating gap <= %d" % MAX_GAP, len(df)))
    return df.copy(), steps


def label_outcome(row):
    """Return "higher wins", "upset" or "draw" for one game."""
    if row["result"] == "1/2-1/2":
        return "draw"
    white_won = row["result"] == "1-0"
    if white_won == (row["higher_rated_color"] == "white"):
        return "higher wins"
    return "upset"


def prepare_rq2(df):
    """Filter games and add higher_rated_color, outcome and gap_bin."""
    df, _ = filter_steps(df)
    df["higher_rated_color"] = (
        (df["white_elo"] > df["black_elo"])
        .map({True: "white", False: "black"})
    )
    df["outcome"] = df.apply(label_outcome, axis=1)
    df["gap_bin"] = pd.cut(df["rating_gap"], bins=GAP_BINS,
                           labels=GAP_LABELS)
    return df.reset_index(drop=True)


def drop_small_time_controls(df, min_games=MIN_GAMES):
    """Remove time controls with fewer than min_games games.

    Returns (kept DataFrame, list of dropped time controls). Rates and
    tests based on a handful of games would be misleading.
    """
    counts = df["time_control"].value_counts()
    small = sorted(counts[counts < min_games].index)
    return df[~df["time_control"].isin(small)].copy(), small


def outcome_rates(df):
    """Games, outcome rates and upset-rate CI per time control and bin."""
    rows = []
    for (tc, gap), group in df.groupby(["time_control", "gap_bin"],
                                       observed=True):
        n = len(group)
        counts = group["outcome"].value_counts()
        upsets = int(counts.get("upset", 0))
        low, high = wilson_ci(upsets, n)
        rows.append({
            "time_control": tc, "gap_bin": gap, "games": n,
            "higher_win_rate": counts.get("higher wins", 0) / n,
            "upset_rate": upsets / n,
            "draw_rate": counts.get("draw", 0) / n,
            "upset_ci_low": low, "upset_ci_high": high,
        })
    return pd.DataFrame(rows)


def upset_test(df):
    """Chi-square test of upset vs not-upset across time controls.

    H0: within the given games, the upset rate is the same in every
    time control. Also checks the test's assumption that every
    expected count is at least 5.
    """
    table = pd.crosstab(df["time_control"], df["outcome"] == "upset")
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    chi2, p_value, dof, expected = chi2_contingency(table)
    return {
        "chi2": round(float(chi2), 3), "p_value": float(p_value),
        "dof": int(dof), "min_expected": round(float(expected.min()), 1),
        "expected_ok": bool((expected >= 5).all()),
        "cramers_v": round(cramers_v(chi2, table), 4),
    }


def cramers_v(chi2, table):
    """Cramer's V effect size for a contingency table (0 = no link)."""
    n = table.to_numpy().sum()
    smaller_side = min(table.shape) - 1
    if n == 0 or smaller_side == 0:
        return float("nan")
    return math.sqrt(chi2 / (n * smaller_side))


def tests_by_gap_bin(df):
    """Run upset_test() within each gap bin and on all bins together."""
    results = {}
    for gap in GAP_LABELS:
        results[gap] = upset_test(df[df["gap_bin"] == gap])
    results["all bins"] = upset_test(df)
    return results


def upset_counts(df):
    """Return {time_control: (upsets, games)} for the given games."""
    counts = {}
    for tc, group in df.groupby("time_control"):
        counts[tc] = (int((group["outcome"] == "upset").sum()), len(group))
    return counts


def tost_p_value(diff, se, margin=EQUIV_MARGIN):
    """Two one-sided tests (TOST) p-value for equivalence.

    H0: |true difference| >= margin. H1: |true difference| < margin.
    A small p-value means the difference is within +/- margin. Uses
    the normal approximation, which is fine for thousands of games.
    """
    if se == 0:
        return 0.0 if abs(diff) < margin else 1.0
    p_lower = 1 - norm.cdf((diff + margin) / se)
    p_upper = norm.cdf((diff - margin) / se)
    return float(max(p_lower, p_upper))


def pairwise_differences(df, margin=EQUIV_MARGIN, alpha=ALPHA):
    """Upset-rate differences between time controls in each gap bin.

    For each gap bin and pair (a, b) in PAIRS: the difference
    rate(a) - rate(b), its 95% Newcombe CI, and a TOST equivalence
    test. TOST p-values are Holm-corrected across all rows, and a row
    is "equivalent" when its corrected p-value is below alpha.
    """
    rows = []
    for gap in GAP_LABELS:
        counts = upset_counts(df[df["gap_bin"] == gap])
        for a, b in PAIRS:
            if a not in counts or b not in counts:
                continue
            (xa, na), (xb, nb) = counts[a], counts[b]
            diff, low, high = su.diff_ci(xa, na, xb, nb)
            pa, pb = xa / na, xb / nb
            se = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
            rows.append({
                "gap_bin": gap, "pair": "%s - %s" % (a, b),
                "difference": diff, "ci_low": low, "ci_high": high,
                "tost_p": tost_p_value(diff, se, margin),
            })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["tost_p_holm"] = su.holm(table["tost_p"].tolist())
    table["equivalent"] = table["tost_p_holm"] < alpha
    return table


def decisive_upset_rates(df):
    """Upset share among decisive games (draws removed).

    Bullet has fewer draws, which could raise its upset rate in the
    main test. Returns per-bin rates and a chi-square test per bin.
    """
    decisive = df[df["outcome"] != "draw"]
    rates = (decisive.groupby(["gap_bin", "time_control"], observed=True)
             ["outcome"].apply(lambda s: (s == "upset").mean())
             .rename("upset_share_decisive").reset_index())
    tests = {gap: upset_test(decisive[decisive["gap_bin"] == gap])
             for gap in GAP_LABELS}
    return rates, tests


def elo_expected(gap):
    """Elo expected score of the higher-rated player for a rating gap."""
    return 1 / (1 + 10 ** (-gap / 400))


def higher_rated_results(df):
    """Higher-rated win rate (95% CI) and score vs. Elo expectation.

    Score counts a draw as half a win, the same way the Elo formula
    does, so the two columns can be compared directly.
    """
    rows = []
    groups = [(gap, df[df["gap_bin"] == gap]) for gap in GAP_LABELS]
    groups.append(("1-200", df))
    for gap, group in groups:
        n = len(group)
        if n == 0:
            continue
        wins = int((group["outcome"] == "higher wins").sum())
        draws = int((group["outcome"] == "draw").sum())
        low, high = wilson_ci(wins, n)
        rows.append({
            "gap_bin": gap, "games": n, "higher_win_rate": wins / n,
            "ci_low": low, "ci_high": high,
            "higher_score": (wins + 0.5 * draws) / n,
            "elo_expected_score": group["rating_gap"].map(
                elo_expected).mean(),
        })
    return pd.DataFrame(rows)


def capped_sensitivity(df, k, n_seeds=N_SEEDS):
    """Re-run the per-bin tests on samples capped at k games/player.

    Returns one row per (seed, gap bin) with the chi-square p-value and
    the bullet - rapid upset-rate difference in that capped sample.
    """
    rows = []
    for seed in range(n_seeds):
        capped = su.cap_games_per_player(df, k, seed)
        for gap in GAP_LABELS:
            part = capped[capped["gap_bin"] == gap]
            test = upset_test(part)
            counts = upset_counts(part)
            diff = float("nan")
            if "bullet" in counts and "rapid" in counts:
                diff = (counts["bullet"][0] / counts["bullet"][1]
                        - counts["rapid"][0] / counts["rapid"][1])
            rows.append({
                "k": k, "seed": seed, "gap_bin": gap, "games": len(part),
                "p_value": test["p_value"] if test else float("nan"),
                "bullet_minus_rapid": diff,
            })
    return pd.DataFrame(rows)


def summarize_sensitivity(runs, alpha=ALPHA):
    """Summarize capped_sensitivity() output for each k and gap bin."""
    def describe(group):
        diffs = group["bullet_minus_rapid"]
        return pd.Series({
            "median_games": group["games"].median(),
            "share_p_below_alpha": (group["p_value"] < alpha).mean(),
            "median_p": group["p_value"].median(),
            "median_diff": diffs.median(),
            "diff_2.5%": diffs.quantile(0.025),
            "diff_97.5%": diffs.quantile(0.975),
        })
    runs = runs.assign(gap_bin=pd.Categorical(
        runs["gap_bin"], categories=GAP_LABELS, ordered=True))
    return (runs.groupby(["k", "gap_bin"], observed=True)
            [runs.columns.tolist()].apply(describe).reset_index())


def repeat_players(df):
    """Summarize how often the same player appears (independence check)."""
    players = pd.concat([df["white_player"], df["black_player"]]).dropna()
    if players.empty:
        return None
    per_player = players.value_counts()
    return {
        "games": len(df),
        "unique_players": len(per_player),
        "median_games_per_player": float(per_player.median()),
        "max_games_one_player": int(per_player.max()),
        "share_players_one_game": float((per_player == 1).mean()),
    }


def plot_games_per_time_control(df, name, folder):
    """Bar chart of the number of RQ2 games in each time control."""
    counts = df["time_control"].value_counts().reindex(
        TIME_CONTROLS, fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index, counts.values, color="#4C72B0")
    ax.set_title("Games per time control (rating gap 1-200)")
    ax.set_xlabel("Time control")
    ax.set_ylabel("Number of games")
    for i, value in enumerate(counts.values):
        ax.annotate("%d" % value, (i, value), ha="center", va="bottom")
    return save(fig, folder, name, "games_per_time_control")


def plot_gap_histogram(df, name, folder):
    """Overlaid histograms of rating gap, one per time control."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for tc in TIME_CONTROLS:
        gaps = df.loc[df["time_control"] == tc, "rating_gap"]
        if gaps.empty:
            continue
        ax.hist(gaps, bins=range(0, MAX_GAP + 10, 10), density=True,
                histtype="step", linewidth=2, label=tc)
    ax.set_title("Rating gap distribution by time control "
                 "(rating gap 1-200)")
    ax.set_xlabel("Rating gap (points)")
    ax.set_ylabel("Share of games (density)")
    ax.legend(title="Time control")
    return save(fig, folder, name, "rating_gap_histogram")


def plot_upset_rates(rates, name, folder):
    """Grouped bars of upset rate by gap bin and time control, with CIs."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    present = [tc for tc in TIME_CONTROLS
               if tc in set(rates["time_control"])]
    width = 0.25
    for i, tc in enumerate(present):
        part = rates[rates["time_control"] == tc].set_index("gap_bin")
        part = part.reindex(GAP_LABELS)
        offset = (i - (len(present) - 1) / 2) * width
        x = [j + offset for j in range(len(GAP_LABELS))]
        errors = [part["upset_rate"] - part["upset_ci_low"],
                  part["upset_ci_high"] - part["upset_rate"]]
        ax.bar(x, part["upset_rate"] * 100, width, label=tc,
               yerr=[e * 100 for e in errors], capsize=3)
    ax.set_xticks(range(len(GAP_LABELS)))
    ax.set_xlim(-0.5, len(GAP_LABELS) - 0.5)
    ax.set_xticklabels(GAP_LABELS)
    if len(present) == 1:
        title = "Upset rate by rating gap (%s games)" % present[0]
    else:
        title = "Upset rate by rating gap and time control"
    ax.set_title(title)
    ax.set_xlabel("Rating gap bin (points)")
    ax.set_ylabel("Upset rate (%), 95% Wilson CI")
    ax.legend(title="Time control")
    return save(fig, folder, name, "upset_rate_by_gap")


def plot_differences(diffs, name, folder, margin=EQUIV_MARGIN):
    """Upset-rate differences with 95% CIs and the equivalence band."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pairs = [p for p in diffs["pair"].unique()]
    width = 0.25
    ax.axhspan(-margin * 100, margin * 100, color="#9fd8a8", alpha=0.35,
               label="equivalence margin (+/- %.0f pts)" % (margin * 100))
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    for i, pair in enumerate(pairs):
        part = diffs[diffs["pair"] == pair].set_index("gap_bin")
        part = part.reindex(GAP_LABELS)
        offset = (i - (len(pairs) - 1) / 2) * width
        x = [j + offset for j in range(len(GAP_LABELS))]
        errors = [(part["difference"] - part["ci_low"]) * 100,
                  (part["ci_high"] - part["difference"]) * 100]
        ax.errorbar(x, part["difference"] * 100, yerr=errors, fmt="o",
                    capsize=4, label=pair)
    ax.set_xticks(range(len(GAP_LABELS)))
    ax.set_xticklabels(GAP_LABELS)
    ax.set_ylim(-3, 3)
    ax.set_title("Difference in upset rate between time controls")
    ax.set_xlabel("Rating gap bin (points)")
    ax.set_ylabel("Difference (percentage points), 95% CI")
    ax.legend(fontsize=8)
    return save(fig, folder, name, "upset_differences")


def save(fig, folder, name, kind):
    """Save a figure as figures/rq2_<dataset>_<kind>.png and close it."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "rq2_%s_%s.png" % (name.lower(), kind))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_dataset(name, df, figures=("upset",), folder=FIGURE_DIR,
                n_seeds=N_SEEDS, results_folder=RESULTS_DIR):
    """Print every RQ2 result for one dataset and save figures/tables.

    figures chooses which charts to save: any of "counts" (games per
    time control), "histogram" (rating gap), "upset" (upset rates) and
    "differences" (differences with the equivalence band). n_seeds is
    the number of capped samples per k in the repeated-player check
    (0 skips it).
    """
    print("\n" + "=" * 60 + "\nRQ2: %s\n" % name + "=" * 60)
    _, steps = filter_steps(df)
    print("Rows left after each filter:")
    for step, rows in steps:
        print("  %-28s %d" % (step, rows))
    rq2 = prepare_rq2(df)
    columns = ["time_control", "rating_gap", "gap_bin",
               "higher_rated_color", "outcome", "result"]
    print("\nMissing data in RQ2 columns:\n", eu.missing_report(rq2[columns]))
    summary = eu.summarize(rq2, ["rating_gap"],
                           ["time_control", "gap_bin",
                            "higher_rated_color", "outcome"])
    eu.print_summary(name + " (RQ2 games)", summary)
    compared, small = drop_small_time_controls(rq2)
    if small:
        print("\nNote: %s left out of rates, tests and the upset chart "
              "(fewer than %d games)." % (", ".join(small), MIN_GAMES))
    rates = outcome_rates(compared)
    print("\nOutcome rates by time control and gap bin:\n",
          rates.round(3).to_string(index=False))
    print("\nChi-square tests (H0: equal upset rate across time "
          "controls):")
    for gap, result in tests_by_gap_bin(compared).items():
        if result is None:
            result = "not testable (fewer than 2 time controls)"
        print("  %-9s %s" % (gap, result))
    diffs = pairwise_differences(compared)
    print("\nUpset-rate differences (95%% Newcombe CI) and TOST "
          "equivalence (margin +/- %.0f points, Holm-corrected):"
          % (EQUIV_MARGIN * 100))
    print(diffs.round(4).to_string(index=False))
    rates_decisive, tests_decisive = decisive_upset_rates(compared)
    print("\nDecisive games only (draws removed):\n",
          rates_decisive.round(4).to_string(index=False))
    for gap, result in tests_decisive.items():
        print("  %-9s %s" % (gap, result))
    higher = higher_rated_results(compared)
    print("\nHigher-rated player results vs. Elo expectation:\n",
          higher.round(4).to_string(index=False))
    print("\nRepeat players (independence check):", repeat_players(rq2))
    sensitivity = None
    if n_seeds > 0:
        runs = pd.concat([capped_sensitivity(compared, k, n_seeds)
                          for k in CAP_KS])
        sensitivity = summarize_sensitivity(runs)
        print("\nCapped samples (each player in at most k games, %d "
              "seeds per k):\n" % n_seeds,
              sensitivity.round(4).to_string(index=False))
    save_tables(results_folder, name, {
        "rates": rates, "differences": diffs,
        "decisive_rates": rates_decisive, "higher_rated": higher,
        "capped_sensitivity": sensitivity,
    })
    print("\nGames per time control:\n",
          rq2["time_control"].value_counts().reindex(
              TIME_CONTROLS, fill_value=0))
    plots = {
        "counts": lambda: plot_games_per_time_control(rq2, name, folder),
        "histogram": lambda: plot_gap_histogram(rq2, name, folder),
        "upset": lambda: plot_upset_rates(rates, name, folder),
        "differences": lambda: plot_differences(diffs, name, folder),
    }
    for kind in figures:
        print("Saved", plots[kind]())
    return rq2, rates


def save_tables(folder, name, tables):
    """Save each non-empty result table as results/rq2_<name>_<key>.csv."""
    os.makedirs(folder, exist_ok=True)
    for key, table in tables.items():
        if table is not None and not table.empty:
            path = os.path.join(folder, "rq2_%s_%s.csv"
                                % (name.lower(), key))
            table.to_csv(path, index=False)


def main():
    """Run the RQ2 analysis on the Lichess sample."""
    lichess = pd.read_parquet(LICHESS_PATH)
    run_dataset("Lichess", lichess,
                figures=("upset", "differences", "histogram"))


if __name__ == "__main__":
    main()
