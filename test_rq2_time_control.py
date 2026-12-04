"""Tests for rq2_time_control.py using small hand-checked DataFrames."""
import os
import tempfile

import pandas as pd

import data_loader as dl
import rq2_time_control as rq2


def games(rows):
    """Build a DataFrame in the shared schema from (w, b, result, tc)."""
    df = pd.DataFrame(rows, columns=["white_elo", "black_elo", "result",
                                     "time_control"])
    df["opening_family"] = "Italian Game"
    df["white_player"] = ["w%d" % i for i in range(len(df))]
    df["black_player"] = ["b%d" % i for i in range(len(df))]
    return dl.add_rating_columns(df)


def small():
    """Eight games; four survive the RQ2 filters."""
    return games([
        (1550, 1500, "1-0", "blitz"),        # higher (white) wins, gap 50
        (1500, 1551, "1-0", "blitz"),        # upset, gap 51
        (1700, 1500, "1/2-1/2", "bullet"),   # draw, gap 200
        (1500, 1600, "1-0", "rapid"),        # upset, gap 100
        (1500, 1500, "1-0", "blitz"),        # equal ratings: dropped
        (1500, 1701, "0-1", "blitz"),        # gap 201: dropped
        (1500, 1400, "1-0", None),           # classical: dropped
        (1500, 1450, "0-1", "classical"),    # not a valid tc: dropped
    ])


def test_filter_steps():
    df, steps = rq2.filter_steps(small())
    assert [rows for _, rows in steps] == [8, 6, 5, 4]
    assert len(df) == 4


def test_prepare_rq2_labels():
    df = rq2.prepare_rq2(small())
    assert df["higher_rated_color"].tolist() == [
        "white", "black", "white", "black"]
    assert df["outcome"].tolist() == [
        "higher wins", "upset", "draw", "upset"]


def test_gap_bin_boundaries():
    df = rq2.prepare_rq2(small())
    assert df["gap_bin"].astype(str).tolist() == [
        "1-50", "51-100", "101-200", "51-100"]


def test_wilson_ci():
    low, high = rq2.wilson_ci(5, 10)
    assert abs(low - 0.2366) < 1e-3
    assert abs(high - 0.7634) < 1e-3
    low, high = rq2.wilson_ci(0, 20)
    assert low == 0 or abs(low) < 1e-12
    assert 0 < high < 0.2
    assert all(pd.isna(v) for v in rq2.wilson_ci(0, 0))


def test_outcome_rates():
    rates = rq2.outcome_rates(rq2.prepare_rq2(small()))
    blitz = rates[(rates["time_control"] == "blitz")
                  & (rates["gap_bin"] == "51-100")].iloc[0]
    assert blitz["games"] == 1
    assert blitz["upset_rate"] == 1.0
    assert rates["games"].sum() == 4


def big_table(bullet_upsets, blitz_upsets, n=100):
    """n games each of bullet and blitz with the given upset counts."""
    rows = []
    for tc, upsets in [("bullet", bullet_upsets), ("blitz", blitz_upsets)]:
        rows += [(1500, 1560, "1-0", tc)] * upsets
        rows += [(1560, 1500, "1-0", tc)] * (n - upsets)
    return rq2.prepare_rq2(games(rows))


def test_upset_test_detects_difference():
    result = rq2.upset_test(big_table(50, 10))
    assert result["p_value"] < 0.001
    assert result["expected_ok"]
    same = rq2.upset_test(big_table(30, 30))
    assert same["p_value"] > 0.5


def test_upset_test_expected_count_check():
    result = rq2.upset_test(big_table(1, 0, n=6))
    assert not result["expected_ok"]
    assert result["min_expected"] < 5


def test_upset_test_needs_two_groups():
    one_tc = games([(1550, 1500, "1-0", "blitz"),
                    (1500, 1550, "1-0", "blitz")])
    assert rq2.upset_test(rq2.prepare_rq2(one_tc)) is None


def test_drop_small_time_controls():
    df = big_table(10, 10, n=40)
    extra = rq2.prepare_rq2(games([(1550, 1500, "1-0", "rapid")] * 2))
    kept, small = rq2.drop_small_time_controls(pd.concat([df, extra]))
    assert small == ["rapid"]
    assert set(kept["time_control"]) == {"bullet", "blitz"}
    assert len(kept) == 80


def test_repeat_players():
    df = games([(1550, 1500, "1-0", "blitz")] * 3)
    df["white_player"] = ["ann", "ann", "bo"]
    df["black_player"] = ["cy", "dee", "ann"]
    summary = rq2.repeat_players(df)
    assert summary["unique_players"] == 4
    assert summary["max_games_one_player"] == 3
    assert summary["share_players_one_game"] == 0.75


def test_figures_are_saved():
    df = big_table(30, 20)
    rates = rq2.outcome_rates(df)
    with tempfile.TemporaryDirectory() as folder:
        paths = [rq2.plot_games_per_time_control(df, "Test", folder),
                 rq2.plot_gap_histogram(df, "Test", folder),
                 rq2.plot_upset_rates(rates, "Test", folder)]
        assert all(os.path.exists(path) for path in paths)
        assert os.path.basename(paths[2]) == "rq2_test_upset_rate_by_gap.png"


def test_cramers_v():
    # All bullet games are upsets, no blitz games are: a perfect link.
    # chi2_contingency uses Yates' correction on 2x2 tables, so V is
    # slightly below 1.
    strong = rq2.upset_test(big_table(100, 0))
    assert 0.95 < strong["cramers_v"] <= 1.0
    none = rq2.upset_test(big_table(30, 30))
    assert none["cramers_v"] == 0


def test_tost_p_value():
    # difference 0 with a tiny standard error: clearly equivalent
    assert rq2.tost_p_value(0.0, 0.002) < 0.001
    # difference of 5 points: clearly not within +/- 2 points
    assert rq2.tost_p_value(0.05, 0.005) > 0.99
    # exactly on the margin: p = 0.5
    assert abs(rq2.tost_p_value(0.02, 0.01) - 0.5) < 1e-9


def test_pairwise_differences_equivalent():
    """Equal upset rates with many games are shown to be equivalent."""
    diffs = rq2.pairwise_differences(big_table(3000, 3000, n=10000))
    row = diffs.iloc[0]
    assert row["pair"] == "bullet - blitz"
    assert row["difference"] == 0
    assert row["ci_low"] < 0 < row["ci_high"]
    assert bool(row["equivalent"])


def test_pairwise_differences_big_gap_not_equivalent():
    diffs = rq2.pairwise_differences(big_table(50, 10))
    row = diffs.iloc[0]
    assert abs(row["difference"] - 0.4) < 1e-9
    assert row["ci_low"] > 0
    assert not bool(row["equivalent"])


def test_small_sample_is_not_equivalent():
    """No difference but few games: NOT shown to be equivalent.

    This is the point of the grader's comment: no significant
    difference is not the same as showing the rates are equal.
    """
    df = big_table(10, 10, n=40)
    assert rq2.upset_test(df)["p_value"] > 0.5
    row = rq2.pairwise_differences(df).iloc[0]
    assert not bool(row["equivalent"])


def test_decisive_upset_rates():
    df = rq2.prepare_rq2(games([
        (1550, 1500, "1-0", "blitz"),       # higher wins
        (1550, 1500, "0-1", "blitz"),       # upset
        (1550, 1500, "1/2-1/2", "blitz"),   # draw: removed
        (1550, 1500, "0-1", "bullet"),      # upset
    ]))
    rates, _ = rq2.decisive_upset_rates(df)
    blitz = rates[rates["time_control"] == "blitz"].iloc[0]
    assert blitz["upset_share_decisive"] == 0.5
    bullet = rates[rates["time_control"] == "bullet"].iloc[0]
    assert bullet["upset_share_decisive"] == 1.0


def test_elo_expected():
    assert rq2.elo_expected(0) == 0.5
    assert abs(rq2.elo_expected(400) - 10 / 11) < 1e-9


def test_higher_rated_results():
    df = rq2.prepare_rq2(games([
        (1550, 1500, "1-0", "blitz"),       # higher wins, gap 50
        (1550, 1500, "1/2-1/2", "blitz"),   # draw, gap 50
    ]))
    row = rq2.higher_rated_results(df).iloc[0]
    assert row["gap_bin"] == "1-50"
    assert row["higher_win_rate"] == 0.5
    assert row["higher_score"] == 0.75
    assert abs(row["elo_expected_score"] - rq2.elo_expected(50)) < 1e-9


def test_capped_sensitivity():
    df = big_table(30, 30, n=100)
    df["white_player"] = ["p%d" % (i % 20) for i in range(len(df))]
    df["black_player"] = ["q%d" % (i % 25) for i in range(len(df))]
    runs = rq2.capped_sensitivity(df, k=1, n_seeds=3)
    assert len(runs) == 3 * len(rq2.GAP_LABELS)
    # 45 players, each in at most one game, two players per game
    assert runs.groupby("seed")["games"].sum().max() <= 22
    summary = rq2.summarize_sensitivity(runs)
    assert set(summary["k"]) == {1}


def test_differences_figure_is_saved():
    diffs = rq2.pairwise_differences(big_table(30, 20))
    with tempfile.TemporaryDirectory() as folder:
        path = rq2.plot_differences(diffs, "Test", folder)
        assert os.path.basename(path) == "rq2_test_upset_differences.png"
        assert os.path.exists(path)


def main():
    """Run every test function in this file without pytest."""
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print("passed:", test.__name__)


if __name__ == "__main__":
    main()
