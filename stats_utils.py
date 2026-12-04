"""Shared statistics helpers used by more than one research question.

- wilson_ci(): confidence interval for one proportion.
- diff_ci(): confidence interval for the difference of two proportions
  (Newcombe's hybrid score method, built from two Wilson intervals).
- holm(): Holm correction for running many tests at once.
- cap_games_per_player(): random subsample where every player appears
  in at most k games, as White or Black. Games by the same player are
  not independent, so re-running a test on capped samples shows whether
  repeated players change the conclusion.
"""
import math

import numpy as np
from scipy.stats import norm


def z_value(level):
    """Two-sided normal critical value, e.g. 1.96 for level=0.95."""
    return float(norm.ppf(1 - (1 - level) / 2))


def wilson_ci(successes, n, level=0.95):
    """Wilson score confidence interval for a proportion.

    Returns (low, high). Returns (nan, nan) when n is 0.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    z = z_value(level)
    p = successes / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (center - half, center + half)


def diff_ci(x1, n1, x2, n2, level=0.95):
    """Newcombe confidence interval for p1 - p2.

    x1 of n1 and x2 of n2 are the successes and group sizes. Returns
    (difference, low, high). Works better than the simple Wald interval
    when a proportion is near 0 or 1 or a group is small.
    """
    p1 = x1 / n1
    p2 = x2 / n2
    low1, high1 = wilson_ci(x1, n1, level)
    low2, high2 = wilson_ci(x2, n2, level)
    diff = p1 - p2
    low = diff - math.sqrt((p1 - low1) ** 2 + (high2 - p2) ** 2)
    high = diff + math.sqrt((high1 - p1) ** 2 + (p2 - low2) ** 2)
    return (diff, low, high)


def holm(p_values):
    """Holm-adjusted p-values, in the same order as the input.

    Reject a hypothesis when its adjusted p-value is below alpha. This
    keeps the chance of any false positive across all tests at alpha.
    """
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    m = len(p_values)
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        value = min(1.0, (m - rank) * p_values[i])
        running_max = max(running_max, value)
        adjusted[i] = running_max
    return adjusted


def cap_games_per_player(df, k, seed, white="white_player",
                         black="black_player"):
    """Random subsample where no player appears in more than k games.

    Games are visited in a random order (set by seed). A game is kept
    only if both of its players have been used fewer than k times so
    far. A player counts once per game, whether they played White or
    Black. Games with a missing player name are dropped.
    """
    df = df.dropna(subset=[white, black])
    order = np.random.default_rng(seed).permutation(len(df))
    whites = df[white].to_numpy()
    blacks = df[black].to_numpy()
    used = {}
    keep = []
    for i in order:
        w, b = whites[i], blacks[i]
        if used.get(w, 0) < k and used.get(b, 0) < k:
            used[w] = used.get(w, 0) + 1
            used[b] = used.get(b, 0) + 1
            keep.append(i)
    keep.sort()
    return df.iloc[keep].copy()
