"""
Player-disjoint train/test split for RQ3 (winner prediction).

A game has two players, so a normal group split does not work. Each
player is randomly assigned to "train" or "test". A game is kept only
if both of its players are on the same side; games with one player on
each side ("mixed" games) are dropped. This guarantees that no player
in the test set was seen during training.
"""
import numpy as np
import pandas as pd

from data_loader import load_kaggle

WHITE_COL = 'white_player'
BLACK_COL = 'black_player'
DRAW = '1/2-1/2'
KAGGLE_CSV = 'data/games.csv'
SEED = 163
TEST_FRAC = 0.35
TEST_FRACTIONS = [0.2, 0.25, 0.3, 0.35, 0.4]


def all_players(games: pd.DataFrame,
                white_col: str = WHITE_COL,
                black_col: str = BLACK_COL) -> list:
    """
    Returns a sorted list of every unique username in games, counting
    a player who appears as either White or Black. Sorting makes the
    random assignment reproducible for a given seed.
    """
    players = set(games[white_col]) | set(games[black_col])
    return sorted(players)


def assign_players(players: list, test_frac: float, seed: int) -> set:
    """
    Randomly picks round(test_frac * len(players)) players for the test
    side, using the given seed. Returns the set of test players; every
    other player is on the train side.
    """
    if not 0 < test_frac < 1:
        raise ValueError('test_frac must be between 0 and 1')
    rng = np.random.default_rng(seed)
    n_test = round(test_frac * len(players))
    shuffled = rng.permutation(players)
    return set(shuffled[:n_test])


def player_disjoint_split(games: pd.DataFrame,
                          test_frac: float,
                          seed: int = SEED,
                          white_col: str = WHITE_COL,
                          black_col: str = BLACK_COL) -> tuple:
    """
    Splits games so that no player appears in both train and test.

    Returns (train, test, dropped):
      train   - games where both players are train players
      test    - games where both players are test players
      dropped - mixed games (one player on each side)
    """
    test_players = assign_players(
        all_players(games, white_col, black_col), test_frac, seed)
    white_in_test = games[white_col].isin(test_players)
    black_in_test = games[black_col].isin(test_players)

    train = games[~white_in_test & ~black_in_test]
    test = games[white_in_test & black_in_test]
    dropped = games[white_in_test != black_in_test]
    return train, test, dropped


def players_in(games: pd.DataFrame,
               white_col: str = WHITE_COL,
               black_col: str = BLACK_COL) -> set:
    """Returns the set of usernames that appear in games as either color."""
    return set(games[white_col]) | set(games[black_col])


def split_summary(games: pd.DataFrame,
                  fractions: list = TEST_FRACTIONS,
                  seed: int = SEED,
                  white_col: str = WHITE_COL,
                  black_col: str = BLACK_COL) -> pd.DataFrame:
    """
    Runs the split for each test fraction and returns a table of how
    many games end up in train, test, and dropped (counts and percent).
    Also checks that train and test share no players.
    """
    rows = []
    total = len(games)
    for frac in fractions:
        train, test, dropped = player_disjoint_split(
            games, frac, seed, white_col, black_col)
        overlap = (players_in(train, white_col, black_col)
                   & players_in(test, white_col, black_col))
        assert len(overlap) == 0, 'train and test share players'
        rows.append({
            'test_frac': frac,
            'train_games': len(train),
            'test_games': len(test),
            'dropped_games': len(dropped),
            'train_pct': round(100 * len(train) / total, 1),
            'test_pct': round(100 * len(test) / total, 1),
            'dropped_pct': round(100 * len(dropped) / total, 1),
        })
    return pd.DataFrame(rows)


def load_decisive_games(path: str = KAGGLE_CSV) -> pd.DataFrame:
    """
    Loads the cleaned Kaggle games with the shared loader and removes
    draws, leaving only games that White or Black won.
    """
    games = load_kaggle(path)
    return games[games['result'] != DRAW].reset_index(drop=True)


def main():
    games = load_decisive_games()
    print('Decisive games:', len(games))
    print(split_summary(games).to_string(index=False))

    train, test, dropped = player_disjoint_split(games, TEST_FRAC)
    print(f'\nChosen split (test_frac = {TEST_FRAC}): '
          f'{len(train)} train, {len(test)} test, {len(dropped)} dropped')


if __name__ == '__main__':
    main()
