"""Tests for rq1_openings.py using tiny DataFrames checked by hand."""
import pandas as pd

import rq1_openings as rq1
import stats_utils as su


def small_games() -> pd.DataFrame:
    """Six games in the shared schema, worked out by hand.

    Two have a rating gap of 100 or more and one has no opening, so
    prepare_rq1 should keep only the first three. The first opening
    name has a "#2" suffix that should be removed.
    """
    return pd.DataFrame({
        "white_elo": [1000, 1150, 2100, 1500, 1000, 1800],
        "black_elo": [1050, 1100, 2050, 1700, 1100, 1800],
        "result": ["1-0", "0-1", "1/2-1/2", "1-0", "1-0", "0-1"],
        "opening_family": ["Sicilian Defense #2", "Sicilian Defense",
                           "French Defense", "Italian Game",
                           "Sicilian Defense", None],
        "avg_rating": [1025.0, 1125.0, 2075.0, 1600.0, 1050.0, 1800.0],
        "rating_gap": [50, 50, 50, 200, 100, 0],
        "white_player": ["a", "b", "a", "c", "d", "e"],
        "black_player": ["x", "y", "z", "x", "y", "z"],
    })


def decisive_table(white_wins: dict, black_wins: dict) -> pd.DataFrame:
    """Build decisive games from the number of White and Black wins of
    each opening, e.g. {"A": 8} White wins and {"A": 2} Black wins.
    """
    rows = []
    for opening in white_wins:
        for i in range(white_wins[opening]):
            rows.append({"opening_family": opening, "outcome": "White win"})
        for i in range(black_wins[opening]):
            rows.append({"opening_family": opening, "outcome": "Black win"})
    return pd.DataFrame(rows)


def test_rating_group_boundaries():
    assert rq1.rating_group(1199) == "Beginner"
    assert rq1.rating_group(1200) == "Intermediate"
    assert rq1.rating_group(1599) == "Intermediate"
    assert rq1.rating_group(1600) == "Advanced"
    assert rq1.rating_group(1999.5) == "Advanced"
    assert rq1.rating_group(2000) == "Expert"


def test_outcome_label():
    assert rq1.outcome_label("1-0") == "White win"
    assert rq1.outcome_label("0-1") == "Black win"
    assert rq1.outcome_label("1/2-1/2") == "Draw"


def test_prepare_rq1_filters_and_normalizes():
    games = rq1.prepare_rq1(small_games())
    # gap 200 and gap exactly 100 are dropped; the missing opening too
    assert len(games) == 3
    assert list(games["rating_group"]) == ["Beginner", "Beginner",
                                           "Expert"]
    assert list(games["outcome"]) == ["White win", "Black win", "Draw"]
    # "Sicilian Defense #2" becomes "Sicilian Defense"
    assert list(games["opening_family"]) == ["Sicilian Defense",
                                             "Sicilian Defense",
                                             "French Defense"]


def test_decisive_games_and_draw_rates():
    games = rq1.prepare_rq1(small_games())
    decisive = rq1.decisive_games(games)
    assert len(decisive) == 2

    rates = rq1.draw_rates(games)
    assert rates["Beginner"] == 0.0
    assert rates["Expert"] == 1.0


def test_white_win_rate():
    decisive = decisive_table({"A": 2}, {"A": 1})
    assert abs(rq1.white_win_rate(decisive) - 2 / 3) < 1e-9


def test_opening_counts_min_games():
    decisive = decisive_table({"A": 8, "B": 1}, {"A": 2, "B": 1})
    counts = rq1.opening_counts(decisive, 5)
    # B has only 2 games, so it is dropped
    assert list(counts.index) == ["A"]
    assert counts.loc["A", "games"] == 10
    assert counts.loc["A", "white_wins"] == 8
    assert counts.loc["A", "win_rate"] == 0.8


def test_rank_openings():
    # A: 8 of 10, B: 2 of 10, so the group rate is 0.5
    decisive = decisive_table({"A": 8, "B": 2}, {"A": 2, "B": 8})
    ranked = rq1.rank_openings(decisive, 5)
    assert list(ranked.index) == ["A", "B"]

    # Wilson interval matches the shared helper
    low, high = su.wilson_ci(8, 10)
    assert abs(ranked.loc["A", "ci_low"] - low) < 1e-9
    assert abs(ranked.loc["A", "ci_high"] - high) < 1e-9

    # Hand-computed: binomial test of 8 of 10 against 0.5 gives
    # p = 0.109375, and Holm doubles it for 2 tests
    assert abs(ranked.loc["A", "p_value"] - 0.109375) < 1e-9
    assert abs(ranked.loc["A", "p_holm"] - 0.21875) < 1e-9
    assert not ranked.loc["A", "significant"]


def test_min_games_sensitivity():
    decisive = decisive_table({"A": 8, "B": 2}, {"A": 2, "B": 8})
    result = rq1.min_games_sensitivity(decisive, [5, 15])
    assert list(result["num_openings"]) == [2, 0]
    assert result["top_opening"].iloc[0] == "A"
    assert pd.isna(result["top_opening"].iloc[1])


def test_contingency_table_and_chi_square():
    decisive = decisive_table({"A": 8, "B": 2, "C": 1},
                              {"A": 2, "B": 8, "C": 0})
    table = rq1.contingency_table(decisive, 5)
    # Draws are never in the table, and C (1 game) is dropped
    assert list(table.columns) == ["White win", "Black win"]
    assert list(table.index) == ["A", "B"]

    result = rq1.chi_square_test(decisive, 5)
    assert result["num_openings"] == 2
    assert result["games"] == 20
    # Fewer than 2 openings: no test
    assert rq1.chi_square_test(decisive, 15) is None


def test_expected_count_check():
    big = pd.DataFrame({"White win": [50, 40], "Black win": [40, 50]},
                       index=["A", "B"])
    assert rq1.expected_count_check(big)["assumption_met"]

    small = pd.DataFrame({"White win": [3, 2], "Black win": [2, 3]},
                         index=["A", "B"])
    check = rq1.expected_count_check(small)
    assert not check["assumption_met"]
    assert check["min_expected"] < 5


def test_compare_groups():
    beginner = decisive_table({"A": 6, "B": 3}, {"A": 4, "B": 7})
    expert = decisive_table({"A": 4, "C": 5}, {"A": 6, "C": 5})
    compared = rq1.compare_groups(beginner, expert, 5)
    # Only A is in both groups
    assert list(compared.index) == ["A"]
    assert abs(compared.loc["A", "difference"] - 0.2) < 1e-9
    assert compared.loc["A", "ci_low"] < 0.2 < compared.loc["A", "ci_high"]


def test_spearman_bootstrap_same_ranking():
    beginner = decisive_table({"A": 8, "B": 5, "C": 2},
                              {"A": 2, "B": 5, "C": 8})
    expert = decisive_table({"A": 9, "B": 6, "C": 3},
                            {"A": 1, "B": 4, "C": 7})
    result = rq1.spearman_bootstrap(beginner, expert, 5, 50, 1)
    # Both groups rank A > B > C, so the correlation is 1
    assert result["num_openings"] == 3
    assert abs(result["rho"] - 1.0) < 1e-9
    assert result["ci_low"] <= result["ci_high"]


def test_capped_chi_square_too_few_games():
    games = rq1.prepare_rq1(small_games())
    decisive = rq1.decisive_games(games)
    result = rq1.capped_chi_square(decisive, 1, 5, 3)
    # Too few games for any test, so nothing is reported
    assert result["num_tests"] == 0
    assert result["share_significant"] is None


def test_repeat_player_share():
    games = rq1.prepare_rq1(small_games())
    # Player "a" plays White in 2 of the 3 kept games
    assert abs(rq1.repeat_player_share(games) - 2 / 3) < 1e-9


def main():
    """Run every test function in this file without pytest."""
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_")]
    for test in tests:
        test()
        print("passed:", test.__name__)


if __name__ == "__main__":
    main()
