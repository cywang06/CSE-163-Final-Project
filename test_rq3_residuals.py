"""
Tests for rq3_residuals.py using small hand-made games.
"""
import math

import numpy as np
import pandas as pd

from rq3_residuals import residual_table


def make_games(families: list, white_win: list) -> pd.DataFrame:
    """Returns hand-made decisive games with the given families."""
    return pd.DataFrame({'opening_family': families,
                         'white_win': white_win,
                         'avg_rating': [1500] * len(families)})


def test_perfect_model_has_zero_residuals():
    """If the prediction equals the result, every mean residual is 0."""
    games = make_games(['A', 'A', 'B', 'B'], [1, 0, 1, 0])
    table = residual_table(games, games['white_win'].to_numpy(float))
    assert (table['mean_residual'] == 0).all()
    assert not table['excludes_zero'].any()
    assert not table['significant_holm'].any()


def test_hand_checked_mean_and_ci():
    """
    Family A: results 1, 1, 0 with prediction 0.5 -> residuals 0.5, 0.5,
    -0.5, mean 1/6, sd 0.577, CI half-width 1.96 * 0.577 / sqrt(3).
    """
    games = make_games(['A', 'A', 'A'], [1, 1, 0])
    table = residual_table(games, np.full(3, 0.5))
    row = table.loc['A']
    half = 1.959964 * math.sqrt(1 / 3) / math.sqrt(3)
    assert row['games'] == 3
    assert math.isclose(row['mean_residual'], 1 / 6)
    assert math.isclose(row['ci_low'], 1 / 6 - half, abs_tol=1e-4)
    assert math.isclose(row['ci_high'], 1 / 6 + half, abs_tol=1e-4)


def test_only_top_families_kept():
    """With top=1, only the most common family appears."""
    games = make_games(['A', 'A', 'B'], [1, 0, 1])
    table = residual_table(games, np.full(3, 0.5), top=1)
    assert list(table.index) == ['A']


def main():
    test_perfect_model_has_zero_residuals()
    test_hand_checked_mean_and_ci()
    test_only_top_families_kept()
    print('All residual tests passed')


if __name__ == '__main__':
    main()
