"""
Feature builder for RQ3 (winner prediction).

Works on decisive games in the shared schema from data_loader.py
(white_elo, black_elo, rating_difference, opening_family, result).
Builds two feature sets from the same games:
  - ratings only: White rating, Black rating, rating difference
  - ratings + opening: the above plus one-hot opening family

Opening families come from the shared normalizer in data_loader.py.
Rare families (and missing ones) are pooled into "Other". Which
families count as rare is decided from the TRAINING games only, so the
test set never influences the features (no leakage).
"""
import pandas as pd

from rq3_split import TEST_FRAC, load_decisive_games, player_disjoint_split

RATING_FEATURES = ['white_elo', 'black_elo', 'rating_difference']
WHITE_WIN = '1-0'
DRAW = '1/2-1/2'
MIN_OPENING_COUNT = 30
OTHER = 'Other'
OPENING_PREFIX = 'opening'


def add_label(games: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a copy of decisive games with the label white_win (1 if
    White won, 0 if Black won). Raises a ValueError if any draws are
    present.
    """
    if (games['result'] == DRAW).any():
        raise ValueError('remove draws before building features')
    games = games.copy()
    games['white_win'] = (games['result'] == WHITE_WIN).astype(int)
    return games


def common_openings(train: pd.DataFrame,
                    min_count: int = MIN_OPENING_COUNT) -> list:
    """
    Returns the sorted list of opening families that appear at least
    min_count times in the training games. All other families, and
    games with no family, will be pooled into "Other".
    """
    counts = train['opening_family'].value_counts()
    return sorted(counts[counts >= min_count].index)


def opening_columns(games: pd.DataFrame, kept: list) -> pd.DataFrame:
    """
    Returns one-hot opening columns for games. Families not in kept
    become "Other". The columns are always kept + ["Other"] in the same
    order, so train and test get identical columns.
    """
    family = games['opening_family'].where(
        games['opening_family'].isin(kept), OTHER)
    family = pd.Categorical(family, categories=kept + [OTHER])
    dummies = pd.get_dummies(family, prefix=OPENING_PREFIX, dtype=int)
    dummies.index = games.index
    return dummies


def build_features(train: pd.DataFrame, test: pd.DataFrame,
                   use_opening: bool,
                   min_count: int = MIN_OPENING_COUNT) -> tuple:
    """
    Builds (X_train, X_test, y_train, y_test) from games that already
    went through add_label. With use_opening=False, only the rating
    features are used; with use_opening=True, one-hot opening families
    are added, using the training set to decide which are rare.
    """
    X_train = train[RATING_FEATURES]
    X_test = test[RATING_FEATURES]
    if use_opening:
        kept = common_openings(train, min_count)
        X_train = pd.concat([X_train, opening_columns(train, kept)], axis=1)
        X_test = pd.concat([X_test, opening_columns(test, kept)], axis=1)
    return X_train, X_test, train['white_win'], test['white_win']


def main():
    games = add_label(load_decisive_games())
    train, test, dropped = player_disjoint_split(games, TEST_FRAC)
    for use_opening in [False, True]:
        X_train, X_test, y_train, y_test = build_features(
            train, test, use_opening)
        name = 'ratings + opening' if use_opening else 'ratings only'
        print(f'{name}: X_train {X_train.shape}, X_test {X_test.shape}')

    kept = common_openings(train)
    print(f'\n{len(kept)} opening families kept (>= {MIN_OPENING_COUNT} '
          f'training games); the rest are "{OTHER}"')
    print(f'White win rate - train: {train["white_win"].mean():.3f}, '
          f'test: {test["white_win"].mean():.3f}')


if __name__ == '__main__':
    main()
