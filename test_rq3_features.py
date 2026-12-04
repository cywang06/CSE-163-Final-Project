"""
Tests for rq3_features.py using small hand-made games in the shared
schema from data_loader.py.
"""
import pandas as pd

from rq3_features import (OTHER, RATING_FEATURES, add_label, build_features,
                          common_openings)


def make_games(openings: list, results: list) -> pd.DataFrame:
    """Returns hand-made games with the given openings and results."""
    n = len(openings)
    white = [1500 + 10 * i for i in range(n)]
    black = [1500] * n
    return pd.DataFrame({
        'white_elo': white,
        'black_elo': black,
        'rating_difference': [w - b for w, b in zip(white, black)],
        'opening_family': openings,
        'result': results,
    })


def test_add_label():
    """white_win is 1 only when White won."""
    games = add_label(make_games(['A', 'A'], ['1-0', '0-1']))
    assert list(games['white_win']) == [1, 0]


def test_draws_rejected():
    """Draws must be removed before building features."""
    try:
        add_label(make_games(['A'], ['1/2-1/2']))
        assert False, 'expected ValueError'
    except ValueError:
        pass


def test_rare_openings_use_train_counts_only():
    """
    'B' is rare in train (1 game) but common in test (3 games), so it
    must still be pooled into Other.
    """
    train = add_label(make_games(['A', 'A', 'B'], ['1-0'] * 3))
    test = add_label(make_games(['B', 'B', 'B'], ['0-1'] * 3))
    assert common_openings(train, min_count=2) == ['A']
    X_train, X_test, _, _ = build_features(train, test, True, min_count=2)
    assert list(X_test['opening_' + OTHER]) == [1, 1, 1]
    assert list(X_train.columns) == list(X_test.columns)


def test_missing_opening_goes_to_other():
    """A game with no opening family (None) is counted as Other."""
    train = add_label(make_games(['A', 'A', None], ['1-0'] * 3))
    X_train, _, _, _ = build_features(train, train, True, min_count=2)
    assert list(X_train['opening_' + OTHER]) == [0, 0, 1]


def test_feature_columns():
    """Ratings-only has 3 columns; ratings + opening adds one-hot ones."""
    train = add_label(make_games(['A', 'A', 'B'], ['1-0'] * 3))
    test = add_label(make_games(['A'], ['0-1']))
    X_train, _, y_train, _ = build_features(train, test, False)
    assert list(X_train.columns) == RATING_FEATURES
    assert list(y_train) == [1, 1, 1]
    X_train, _, _, _ = build_features(train, test, True, min_count=2)
    assert list(X_train.columns) == RATING_FEATURES + [
        'opening_A', 'opening_' + OTHER]


def main():
    test_add_label()
    test_draws_rejected()
    test_rare_openings_use_train_counts_only()
    test_missing_opening_goes_to_other()
    test_feature_columns()
    print('All feature tests passed')


if __name__ == '__main__':
    main()
