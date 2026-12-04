"""
Tests for the player-disjoint split in rq3_split.py, using small
hand-made games where the correct answer can be checked by hand.
"""
import pandas as pd

from rq3_split import (assign_players, player_disjoint_split, players_in,
                       split_summary)


def make_games() -> pd.DataFrame:
    """Returns 6 hand-made games among players a-f."""
    return pd.DataFrame({
        'white_player': ['a', 'b', 'c', 'd', 'a', 'e'],
        'black_player': ['b', 'c', 'd', 'e', 'f', 'f'],
        'result': ['1-0', '0-1', '1-0', '0-1', '1-0', '0-1'],
    })


def test_no_overlap_and_mixed_dropped():
    """No player is in both sets, and every game lands in exactly one."""
    games = make_games()
    for seed in range(20):
        train, test, dropped = player_disjoint_split(games, 0.5, seed)
        assert len(players_in(train) & players_in(test)) == 0
        assert len(train) + len(test) + len(dropped) == len(games)
        test_players = assign_players(
            sorted(players_in(games)), 0.5, seed)
        for _, game in dropped.iterrows():
            # exactly one player of a dropped game is a test player
            assert ((game['white_player'] in test_players)
                    != (game['black_player'] in test_players))


def test_same_seed_same_split():
    """The split is reproducible for a fixed seed."""
    games = make_games()
    first = player_disjoint_split(games, 0.5, seed=1)
    second = player_disjoint_split(games, 0.5, seed=1)
    for a, b in zip(first, second):
        assert a.index.equals(b.index)


def test_test_player_count():
    """round(0.5 * 6) = 3 of the 6 players go to the test side."""
    players = ['a', 'b', 'c', 'd', 'e', 'f']
    assert len(assign_players(players, 0.5, seed=0)) == 3


def test_summary_counts_add_up():
    """Each row of the summary accounts for every game."""
    games = make_games()
    summary = split_summary(games, fractions=[0.3, 0.5])
    totals = (summary['train_games'] + summary['test_games']
              + summary['dropped_games'])
    assert (totals == len(games)).all()


def main():
    test_no_overlap_and_mixed_dropped()
    test_same_seed_same_split()
    test_test_player_count()
    test_summary_counts_add_up()
    print('All split tests passed')


if __name__ == '__main__':
    main()
