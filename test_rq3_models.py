"""
Tests for rq3_models.py using small hand-made data where the correct
answer can be worked out by hand.
"""
import math

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from rq3_features import add_label, build_features
from rq3_models import (bootstrap_ci, bootstrap_diff_ci, holm,
                        mcnemar_counts, mcnemar_exact, model_grids, tune)


def test_mcnemar_counts():
    """b counts games only B got right; c counts games only A got right."""
    y = [1, 1, 0, 0, 1]
    pred_a = [1, 0, 0, 1, 0]   # right on games 0, 2
    pred_b = [1, 1, 1, 0, 0]   # right on games 0, 1, 3
    assert mcnemar_counts(y, pred_a, pred_b) == (2, 1)


def test_mcnemar_exact():
    """60 vs 40 disagreements gives p of about 0.057; equal split gives 1."""
    assert math.isclose(mcnemar_exact(60, 40), 0.0569, abs_tol=0.001)
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 0) == 1.0


def test_holm():
    """Hand-worked Holm example: 0.01, 0.04, 0.03 -> 0.03, 0.06, 0.06."""
    adjusted = holm([0.01, 0.04, 0.03])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06])
    assert holm([0.6, 0.9]) == [1.0, 1.0]


def test_bootstrap_ci():
    """CI contains the observed accuracy and is the same for one seed."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    pred = np.where(rng.random(200) < 0.7, y, 1 - y)
    low, high = bootstrap_ci(y, pred, accuracy_score, n_boot=200)
    assert low <= accuracy_score(y, pred) <= high
    assert (low, high) == bootstrap_ci(y, pred, accuracy_score, n_boot=200)


def test_bootstrap_diff_ci_identical_models():
    """Two identical models have an accuracy difference of exactly 0."""
    y = np.array([1, 0, 1, 1, 0, 0])
    pred = np.array([1, 1, 1, 0, 0, 0])
    assert bootstrap_diff_ci(y, pred, pred, n_boot=50) == (0.0, 0.0)


def test_higher_rated_always_wins():
    """
    If the higher-rated player always wins, the ratings-only logistic
    regression should predict every test game correctly.
    """
    rng = np.random.default_rng(1)
    n = 200
    white = rng.integers(1000, 2000, n)
    black = rng.integers(1000, 2000, n)
    keep = white != black
    white, black = white[keep], black[keep]
    games = add_label(pd.DataFrame({
        'white_elo': white, 'black_elo': black,
        'rating_difference': white - black,
        'opening_family': 'A',
        'result': np.where(white > black, '1-0', '0-1'),
    }))
    train, test = games.iloc[:150], games.iloc[150:]
    X_train, X_test, y_train, y_test = build_features(train, test, False)
    model, grid = model_grids()['logistic regression']
    search = tune(model, {'logisticregression__C': [10]}, X_train, y_train)
    pred = search.best_estimator_.predict(X_test)
    assert accuracy_score(y_test, pred) >= 0.98


def main():
    test_mcnemar_counts()
    test_mcnemar_exact()
    test_holm()
    test_bootstrap_ci()
    test_bootstrap_diff_ci_identical_models()
    test_higher_rated_always_wins()
    print('All model tests passed')


if __name__ == '__main__':
    main()
