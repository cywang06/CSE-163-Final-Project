"""RQ1: openings and results for evenly matched players.

Research question: Among evenly matched players (rating gap < 100), in
decisive games, which openings give White or Black a higher win rate,
and does this differ between Beginner (<1200) and Expert (2000+) games?

Draws are left out of every rate, table, figure and test, because the
question is about which side wins. The draw rate of each rating group
is printed separately (draws are only about 4% of games).

Run from the repository root:

    python rq1_openings.py

Prints the RQ1 results used in the report and saves the RQ1 figures to
figures/.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest, chi2_contingency, spearmanr

import data_loader as dl
import stats_utils as su

MAX_GAP = 100
MIN_GAMES = 50
MIN_GAMES_OPTIONS = [50, 100, 200]
ALPHA = 0.05
CAP_K = 5
CAP_MIN_GAMES = 20
NUM_SEEDS = 20
NUM_BOOTSTRAP = 1000
SEED = 163
GROUP_ORDER = ["Beginner", "Intermediate", "Advanced", "Expert"]
COMPARED_GROUPS = ["Beginner", "Expert"]
OUTCOME_ORDER = ["White win", "Draw", "Black win"]
DECISIVE = ["White win", "Black win"]
FIGURE_DIR = "figures"


def rating_group(avg_rating: float) -> str:
    """Return the rating group for an average rating.

    Beginner is below 1200, Intermediate is 1200-1599, Advanced is
    1600-1999 and Expert is 2000 or above.
    """
    if avg_rating < 1200:
        return "Beginner"
    elif avg_rating < 1600:
        return "Intermediate"
    elif avg_rating < 2000:
        return "Advanced"
    else:
        return "Expert"


def outcome_label(result: str) -> str:
    """Turn a PGN result ("1-0", "0-1", "1/2-1/2") into a readable label."""
    if result == "1-0":
        return "White win"
    elif result == "0-1":
        return "Black win"
    else:
        return "Draw"


def prepare_rq1(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the games RQ1 uses and add its columns.

    Keeps evenly matched games (rating gap below MAX_GAP) that have an
    opening family, normalizes the opening family with the shared
    loader (so old files get the same names as new ones), then adds
    rating_group and outcome columns. Draws are still included here.
    """
    is_even = df["rating_gap"] < MAX_GAP
    has_opening = df["opening_family"].notna()
    games = df[is_even & has_opening].copy()

    games["opening_family"] = games["opening_family"].apply(
        dl.opening_family)
    games["rating_group"] = games["avg_rating"].apply(rating_group)
    games["outcome"] = games["result"].apply(outcome_label)
    return games


def decisive_games(games: pd.DataFrame) -> pd.DataFrame:
    """Return only the games that White or Black won (no draws)."""
    is_decisive = games["outcome"] != "Draw"
    return games[is_decisive]


def draw_rates(games: pd.DataFrame) -> pd.Series:
    """Return the share of drawn games in each rating group."""
    is_draw = games["outcome"] == "Draw"
    rates = is_draw.groupby(games["rating_group"]).mean()
    return rates.reindex(GROUP_ORDER)


def white_win_rate(decisive: pd.DataFrame) -> float:
    """Return the share of decisive games that White won."""
    is_white_win = decisive["outcome"] == "White win"
    return is_white_win.mean()


def opening_counts(decisive: pd.DataFrame, min_games: int) -> pd.DataFrame:
    """Return the decisive games, White wins and White win rate of each
    opening family, for openings with at least min_games decisive games.
    """
    is_white_win = decisive["outcome"] == "White win"
    by_opening = is_white_win.groupby(decisive["opening_family"])

    counts = pd.DataFrame({
        "games": by_opening.size(),
        "white_wins": by_opening.sum(),
    })
    counts["win_rate"] = counts["white_wins"] / counts["games"]

    enough_games = counts["games"] >= min_games
    return counts[enough_games]


def rank_openings(decisive: pd.DataFrame, min_games: int) -> pd.DataFrame:
    """Rank the openings of one rating group by White's win rate.

    Takes the decisive games of one rating group. For every opening with
    at least min_games games, adds a 95% Wilson confidence interval and
    a binomial test of its White win rate against the group's overall
    White win rate. The p-values are Holm-corrected because many
    openings are tested at once. Sorted from highest to lowest win
    rate; a low White win rate means a high Black win rate.
    """
    counts = opening_counts(decisive, min_games)
    group_rate = white_win_rate(decisive)

    ci_lows = []
    ci_highs = []
    p_values = []
    for opening in counts.index:
        wins = int(counts.loc[opening, "white_wins"])
        games = int(counts.loc[opening, "games"])

        low, high = su.wilson_ci(wins, games)
        ci_lows.append(low)
        ci_highs.append(high)

        test = binomtest(wins, games, group_rate)
        p_values.append(test.pvalue)

    counts["ci_low"] = ci_lows
    counts["ci_high"] = ci_highs
    counts["p_value"] = p_values
    counts["p_holm"] = su.holm(p_values)
    counts["significant"] = counts["p_holm"] < ALPHA
    return counts.sort_values("win_rate", ascending=False)


def min_games_sensitivity(decisive: pd.DataFrame,
                          options: list[int]) -> pd.DataFrame:
    """Re-run rank_openings with each minimum number of games in options.

    Returns one row per minimum with the number of openings that
    qualify, the top opening and its win rate, and how many openings
    are significant after the Holm correction.
    """
    rows = []
    for min_games in options:
        ranked = rank_openings(decisive, min_games)
        num_openings = len(ranked)

        if num_openings == 0:
            top_opening = None
            top_rate = None
        else:
            top_opening = ranked.index[0]
            top_rate = ranked["win_rate"].iloc[0]

        rows.append({
            "min_games": min_games,
            "num_openings": num_openings,
            "top_opening": top_opening,
            "top_win_rate": top_rate,
            "num_significant": ranked["significant"].sum(),
        })
    return pd.DataFrame(rows)


def contingency_table(decisive: pd.DataFrame,
                      min_games: int) -> pd.DataFrame:
    """Return the opening family x (White win, Black win) table of counts,
    using only openings with at least min_games decisive games.
    """
    table = pd.crosstab(decisive["opening_family"], decisive["outcome"])
    table = table.reindex(columns=DECISIVE, fill_value=0)

    enough_games = table.sum(axis=1) >= min_games
    return table[enough_games]


def expected_count_check(table: pd.DataFrame) -> dict:
    """Check the chi-square assumption that every expected count is at
    least 5. Returns the smallest expected count, the share of cells
    below 5, and whether the assumption holds.
    """
    expected = chi2_contingency(table)[3]
    cells_below_5 = (expected < 5).sum()
    share_below_5 = cells_below_5 / expected.size

    return {
        "min_expected": expected.min(),
        "share_below_5": share_below_5,
        "assumption_met": cells_below_5 == 0,
    }


def chi_square_test(decisive: pd.DataFrame, min_games: int) -> dict | None:
    """Chi-square test of independence between opening and winner.

    H0: in this rating group, which side wins does not depend on the
    opening family. Returns the statistic, degrees of freedom, p-value,
    smallest expected count, number of openings and number of games,
    or None when fewer than 2 openings have min_games games.
    """
    table = contingency_table(decisive, min_games)
    if len(table) < 2:
        return None

    chi2, p_value, dof, expected = chi2_contingency(table)
    return {
        "chi2": chi2,
        "dof": dof,
        "p_value": p_value,
        "min_expected": expected.min(),
        "num_openings": len(table),
        "games": int(table.values.sum()),
    }


def compare_groups(beginner: pd.DataFrame, expert: pd.DataFrame,
                   min_games: int) -> pd.DataFrame:
    """Compare White's win rate between Beginner and Expert games for the
    openings with at least min_games decisive games in both groups.

    The difference is Beginner minus Expert, with a 95% Newcombe
    confidence interval. An interval that contains 0 means no clear
    difference for that opening.
    """
    beginner_counts = opening_counts(beginner, min_games)
    expert_counts = opening_counts(expert, min_games)
    common = beginner_counts.index.intersection(expert_counts.index)

    rows = []
    for opening in common:
        beginner_wins = int(beginner_counts.loc[opening, "white_wins"])
        beginner_games = int(beginner_counts.loc[opening, "games"])
        expert_wins = int(expert_counts.loc[opening, "white_wins"])
        expert_games = int(expert_counts.loc[opening, "games"])

        difference, low, high = su.diff_ci(beginner_wins, beginner_games,
                                           expert_wins, expert_games)
        rows.append({
            "opening_family": opening,
            "beginner_rate": beginner_wins / beginner_games,
            "expert_rate": expert_wins / expert_games,
            "difference": difference,
            "ci_low": low,
            "ci_high": high,
        })
    return pd.DataFrame(rows).set_index("opening_family")


def spearman_bootstrap(beginner: pd.DataFrame, expert: pd.DataFrame,
                       min_games: int, num_bootstrap: int,
                       seed: int) -> dict:
    """Spearman rank correlation between the Beginner and Expert White
    win rates of the openings found in both groups, with a 95% bootstrap
    confidence interval.

    Each bootstrap round resamples the games of each group with
    replacement and recomputes the correlation for the same openings.
    A high correlation means the two groups rank the openings alike.
    """
    compared = compare_groups(beginner, expert, min_games)
    openings = compared.index
    rho = spearmanr(compared["beginner_rate"],
                    compared["expert_rate"]).statistic

    rng = np.random.default_rng(seed)
    boot_rhos = []
    for i in range(num_bootstrap):
        beginner_sample = beginner.sample(frac=1, replace=True,
                                          random_state=rng)
        expert_sample = expert.sample(frac=1, replace=True,
                                      random_state=rng)

        beginner_rates = opening_counts(beginner_sample, 1)["win_rate"]
        expert_rates = opening_counts(expert_sample, 1)["win_rate"]
        beginner_rates = beginner_rates.reindex(openings)
        expert_rates = expert_rates.reindex(openings)

        boot_rho = spearmanr(beginner_rates, expert_rates).statistic
        if not np.isnan(boot_rho):
            boot_rhos.append(boot_rho)

    return {
        "num_openings": len(openings),
        "rho": rho,
        "ci_low": np.percentile(boot_rhos, 2.5),
        "ci_high": np.percentile(boot_rhos, 97.5),
    }


def capped_chi_square(decisive: pd.DataFrame, k: int, min_games: int,
                      num_seeds: int) -> dict:
    """Re-run the chi-square test on samples where every player appears in
    at most k games, once for each random seed.

    Takes the decisive games of one rating group. Returns the average
    number of games kept, the number of seeds where the test could run,
    and the share of those seeds with a p-value below ALPHA.
    """
    kept_games = []
    p_values = []
    for seed in range(num_seeds):
        capped = su.cap_games_per_player(decisive, k, SEED + seed)
        kept_games.append(len(capped))

        result = chi_square_test(capped, min_games)
        if result is not None:
            p_values.append(result["p_value"])

    if len(p_values) == 0:
        share_significant = None
        median_p = None
    else:
        share_significant = np.mean(np.array(p_values) < ALPHA)
        median_p = np.median(p_values)

    return {
        "avg_games": np.mean(kept_games),
        "num_tests": len(p_values),
        "share_significant": share_significant,
        "median_p": median_p,
    }


def repeat_player_share(games: pd.DataFrame) -> float:
    """Return the share of games whose White player appears in more
    than one game. A high share weakens the "independent games"
    assumption of the chi-square test.
    """
    games_per_player = games["white_player"].value_counts()
    repeat_players = games_per_player[games_per_player > 1].index
    is_repeat = games["white_player"].isin(repeat_players)
    return is_repeat.mean()


def plot_games_per_group(games: pd.DataFrame, path: str) -> None:
    """Bar chart of the number of evenly matched games per rating group."""
    sns.catplot(x="rating_group", kind="count", data=games,
                order=GROUP_ORDER, color="b")
    plt.title("Evenly matched games per rating group")
    plt.xlabel("Rating group (average rating)")
    plt.ylabel("Number of games")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_top_openings(games: pd.DataFrame, path: str, n: int = 10) -> None:
    """Bar chart of the n most common opening families."""
    top = games["opening_family"].value_counts().head(n).index
    top_games = games[games["opening_family"].isin(top)]

    sns.catplot(y="opening_family", kind="count", data=top_games,
                order=top, color="b")
    plt.title(f"{n} most common opening families (evenly matched games)")
    plt.xlabel("Number of games")
    plt.ylabel("Opening family")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_win_rate_by_group(decisive: pd.DataFrame, path: str) -> None:
    """Bar chart of White's win rate in decisive games for each rating
    group, with 95% Wilson confidence intervals as error bars.
    """
    rates = []
    lower_errors = []
    upper_errors = []
    for group in GROUP_ORDER:
        group_games = decisive[decisive["rating_group"] == group]
        wins = int((group_games["outcome"] == "White win").sum())
        games = len(group_games)

        rate = wins / games
        low, high = su.wilson_ci(wins, games)
        rates.append(rate)
        lower_errors.append(rate - low)
        upper_errors.append(high - rate)

    fig, ax = plt.subplots(1, figsize=(7, 5))
    ax.bar(GROUP_ORDER, rates, yerr=[lower_errors, upper_errors],
           capsize=6, color="b")
    ax.axhline(0.5, linestyle="--", color="gray")
    ax.set_ylim(0.4, 0.6)

    plt.title("White's win rate in decisive games by rating group")
    plt.xlabel("Rating group (average rating)")
    plt.ylabel("White win rate (95% CI)")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_forest_panel(ax, ranked: pd.DataFrame, group_rate: float,
                      title: str) -> None:
    """Draw one forest-plot panel on ax: one row per opening, a dot for
    its White win rate, a bar for its 95% CI and a dashed line for the
    rating group's overall rate. Holm-significant openings are red.
    """
    ordered = ranked.sort_values("win_rate")
    positions = list(range(len(ordered)))

    lower_errors = ordered["win_rate"] - ordered["ci_low"]
    upper_errors = ordered["ci_high"] - ordered["win_rate"]
    colors = ordered["significant"].map({True: "red", False: "b"})

    ax.errorbar(ordered["win_rate"], positions,
                xerr=[lower_errors, upper_errors], fmt="none",
                ecolor="gray", capsize=3)
    ax.scatter(ordered["win_rate"], positions, c=colors, zorder=3)
    ax.axvline(group_rate, linestyle="--", color="black")

    ax.set_yticks(positions)
    ax.set_yticklabels(ordered.index)
    ax.set_xlim(0.25, 0.75)
    ax.set_xlabel("White win rate in decisive games (95% CI)")
    ax.set_title(title)


def plot_forest(beginner: pd.DataFrame, expert: pd.DataFrame,
                path: str) -> None:
    """Forest plot of every opening's White win rate with a 95% CI,
    Beginner on the left and Expert on the right.
    """
    beginner_ranked = rank_openings(beginner, MIN_GAMES)
    expert_ranked = rank_openings(expert, MIN_GAMES)

    fig, [ax1, ax2] = plt.subplots(1, 2, figsize=(14, 8))
    fig.subplots_adjust(wspace=0.6)
    plot_forest_panel(ax1, beginner_ranked, white_win_rate(beginner),
                      "Beginner (<1200)")
    plot_forest_panel(ax2, expert_ranked, white_win_rate(expert),
                      "Expert (2000+)")

    fig.suptitle("White win rate by opening, with the group average "
                 "(dashed line)")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def print_rq1_report(games: pd.DataFrame, min_games: int) -> None:
    """Print every number the RQ1 sections of the report use."""
    decisive = decisive_games(games)
    print("Evenly matched games:", len(games))
    print("Decisive games:", len(decisive))
    print("Opening families:", games["opening_family"].nunique())
    print("\nGames per rating group:")
    print(games["rating_group"].value_counts().reindex(GROUP_ORDER))
    print("\nDraw rate per rating group:")
    print(draw_rates(games).round(4))

    groups = {}
    for group in COMPARED_GROUPS:
        group_games = decisive[decisive["rating_group"] == group]
        groups[group] = group_games

        print("\n=====", group, "=====")
        print("Decisive games:", len(group_games))
        print("White win rate: %.4f" % white_win_rate(group_games))

        ranked = rank_openings(group_games, min_games)
        columns = ["games", "win_rate", "ci_low", "ci_high", "p_value",
                   "p_holm"]
        print("\nOpenings ranked by White win rate:")
        print(ranked[columns].round(4))

        print("\nChi-square test (opening x winner):")
        print(chi_square_test(group_games, min_games))

        print("\nMinimum-games sensitivity:")
        print(min_games_sensitivity(group_games, MIN_GAMES_OPTIONS))

        print("\nCapped at %d games per player (%d seeds):"
              % (CAP_K, NUM_SEEDS))
        print(capped_chi_square(group_games, CAP_K, CAP_MIN_GAMES,
                                NUM_SEEDS))

    beginner = groups["Beginner"]
    expert = groups["Expert"]
    print("\n===== Beginner vs Expert =====")
    print(compare_groups(beginner, expert, min_games).round(4))
    print(spearman_bootstrap(beginner, expert, min_games, NUM_BOOTSTRAP,
                             SEED))

    print("\nShare of games by a repeat White player: %.1f%%"
          % (repeat_player_share(games) * 100))


def main():
    """Load the data, print the RQ1 results and save the RQ1 figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lichess", default="data/lichess_clean.parquet",
                        help="clean Lichess parquet from eda.py")
    parser.add_argument("--min-games", type=int, default=MIN_GAMES,
                        help="minimum decisive games per opening and group")
    args = parser.parse_args()

    pd.set_option("display.width", 120)
    df = pd.read_parquet(args.lichess)
    games = prepare_rq1(df)
    decisive = decisive_games(games)

    sns.set_theme()
    print_rq1_report(games, args.min_games)

    is_beginner = decisive["rating_group"] == "Beginner"
    is_expert = decisive["rating_group"] == "Expert"
    beginner = decisive[is_beginner]
    expert = decisive[is_expert]

    os.makedirs(FIGURE_DIR, exist_ok=True)
    plot_forest(beginner, expert,
                os.path.join(FIGURE_DIR, "rq1_forest.png"))
    plot_win_rate_by_group(
        decisive, os.path.join(FIGURE_DIR, "rq1_win_rate_by_group.png"))
    plot_games_per_group(
        games, os.path.join(FIGURE_DIR, "rq1_games_per_group.png"))
    plot_top_openings(
        games, os.path.join(FIGURE_DIR, "rq1_top_openings.png"))
    print("\nFigures saved to", FIGURE_DIR)


if __name__ == "__main__":
    main()
