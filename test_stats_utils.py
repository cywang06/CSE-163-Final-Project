"""Tests for stats_utils.py using hand-checked values."""
import pandas as pd

import stats_utils as su


def close(a, b, tol=1e-3):
    """True if a and b differ by less than tol."""
    return abs(a - b) < tol


def test_wilson_ci():
    low, high = su.wilson_ci(5, 10)
    assert close(low, 0.2366) and close(high, 0.7634)
    low, high = su.wilson_ci(50, 100)
    assert close(low, 0.4038) and close(high, 0.5962)
    assert all(pd.isna(v) for v in su.wilson_ci(0, 0))


def test_wilson_ci_level():
    """A 90% interval is narrower than a 95% one."""
    low90, high90 = su.wilson_ci(50, 100, level=0.90)
    low95, high95 = su.wilson_ci(50, 100)
    assert low95 < low90 and high90 < high95


def test_diff_ci():
    # Newcombe (1998) example 1: 56/70 vs 48/80 -> 0.2 [0.0524, 0.3339]
    diff, low, high = su.diff_ci(56, 70, 48, 80)
    assert close(diff, 0.2)
    assert close(low, 0.0524) and close(high, 0.3339)


def test_diff_ci_equal_groups():
    """Equal rates give a difference of 0 and a symmetric interval."""
    diff, low, high = su.diff_ci(40, 100, 40, 100)
    assert diff == 0
    assert close(low, -high, 1e-9)
    assert low < 0 < high


def test_holm():
    adjusted = su.holm([0.01, 0.04, 0.03])
    # sorted: 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> max so far 0.06
    assert [round(p, 4) for p in adjusted] == [0.03, 0.06, 0.06]
    assert su.holm([0.9, 0.8]) == [1.0, 1.0]


def players(pairs):
    """DataFrame of games from (white, black) username pairs."""
    return pd.DataFrame(pairs, columns=["white_player", "black_player"])


def appearances(df):
    """Number of games per player, counting White and Black."""
    return pd.concat([df["white_player"], df["black_player"]]).value_counts()


def test_cap_one_game_per_player():
    df = players([("ann", "bo"), ("ann", "cy"), ("bo", "cy"),
                  ("dee", "eve"), ("ann", "dee")])
    for seed in range(20):
        capped = su.cap_games_per_player(df, k=1, seed=seed)
        assert appearances(capped).max() == 1
        assert len(capped) >= 1


def test_cap_keeps_everything_when_k_is_large():
    df = players([("ann", "bo"), ("ann", "cy"), ("bo", "cy")])
    capped = su.cap_games_per_player(df, k=10, seed=0)
    assert len(capped) == 3


def test_cap_counts_both_colors():
    """ann plays White once and Black once: k=1 keeps only one game."""
    df = players([("ann", "bo"), ("cy", "ann")])
    capped = su.cap_games_per_player(df, k=1, seed=0)
    assert len(capped) == 1


def test_cap_same_seed_same_result():
    df = players([("p%d" % (i % 7), "q%d" % (i % 5)) for i in range(40)])
    first = su.cap_games_per_player(df, k=2, seed=3)
    second = su.cap_games_per_player(df, k=2, seed=3)
    assert first.index.tolist() == second.index.tolist()
    assert appearances(first).max() <= 2


def test_cap_drops_missing_players():
    df = players([("ann", None), ("bo", "cy")])
    capped = su.cap_games_per_player(df, k=5, seed=0)
    assert len(capped) == 1


def main():
    """Run every test function in this file without pytest."""
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print("passed:", test.__name__)


if __name__ == "__main__":
    main()
