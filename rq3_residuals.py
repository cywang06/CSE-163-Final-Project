"""
RQ3 EDA: do openings carry information beyond player ratings?

We fit a ratings-only logistic regression and get an out-of-sample
predicted probability that White wins for every decisive game
(5-fold cross-validated predictions). For each common opening family we
then average the residual (actual White win - predicted probability).

If openings add nothing beyond ratings, every family's mean residual
should be close to 0. A family whose 95% CI excludes 0 is one where
White did better (above 0) or worse (below 0) than ratings predicted.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rq3_features import RATING_FEATURES, add_label
from rq3_split import SEED, load_decisive_games
from stats_utils import holm, z_value

FOLDER = Path('figures') / 'rq3'
CV_FOLDS = 5
TOP_FAMILIES = 15
LEVEL = 0.95
ALPHA = 0.05
MAX_ITER = 1000
FIGURE_PNG = 'residual_by_opening.png'
TABLE_CSV = 'residual_by_opening.csv'


def predicted_white_win(games: pd.DataFrame) -> np.ndarray:
    """
    Returns an out-of-sample probability that White wins for every game,
    from a ratings-only logistic regression with 5-fold cross-validated
    predictions (each game is predicted by a model not trained on it).
    """
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=MAX_ITER))
    folds = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    probs = cross_val_predict(model, games[RATING_FEATURES],
                              games['white_win'], cv=folds,
                              method='predict_proba')
    return probs[:, 1]


def residual_table(games: pd.DataFrame, predicted: np.ndarray,
                   top: int = TOP_FAMILIES,
                   level: float = LEVEL) -> pd.DataFrame:
    """
    Returns one row per opening family (the `top` most common), with the
    number of games, mean residual (white_win - predicted), its normal
    CI, the mean average rating of the games, whether the CI excludes 0,
    a two-sided p-value for mean residual = 0, and the Holm-adjusted
    p-value across the families shown. Rows are sorted by mean residual.
    """
    data = games.assign(residual=games['white_win'] - predicted)
    common = data['opening_family'].value_counts().head(top).index
    data = data[data['opening_family'].isin(common)]
    table = data.groupby('opening_family').agg(
        games=('residual', 'size'),
        mean_residual=('residual', 'mean'),
        sd=('residual', 'std'),
        mean_avg_rating=('avg_rating', 'mean'))
    half = z_value(level) * table['sd'] / np.sqrt(table['games'])
    table['ci_low'] = table['mean_residual'] - half
    table['ci_high'] = table['mean_residual'] + half
    table['excludes_zero'] = (table['ci_low'] > 0) | (table['ci_high'] < 0)
    se = table['sd'] / np.sqrt(table['games'])
    z = (table['mean_residual'] / se).fillna(0)
    table['p_value'] = 2 * norm.sf(np.abs(z))
    table['p_holm'] = holm(list(table['p_value']))
    table['significant_holm'] = table['p_holm'] < ALPHA
    return table.drop(columns='sd').sort_values('mean_residual')


def plot_residuals(table: pd.DataFrame, path: Path) -> None:
    """
    Saves a dot plot of each family's mean residual with its 95% CI.
    Families still significant after the Holm correction are drawn in a
    second color.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    y = np.arange(len(table))
    err = [table['mean_residual'] - table['ci_low'],
           table['ci_high'] - table['mean_residual']]
    colors = np.where(table['significant_holm'], 'tab:orange', 'tab:blue')
    for i in range(len(table)):
        ax.errorbar(table['mean_residual'].iloc[i], y[i],
                    xerr=[[err[0].iloc[i]], [err[1].iloc[i]]],
                    fmt='o', color=colors[i], capsize=3)
    ax.axvline(0, color='gray', linestyle='--', linewidth=1)
    labels = [f'{name} (n={n:,})'
              for name, n in zip(table.index, table['games'])]
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Mean residual: actual White win - predicted '
                  '(ratings only), 95% CI')
    ax.set_title('Do openings explain results beyond ratings?\n'
                 f'{len(table)} most common opening families, Kaggle '
                 'decisive games')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    games = add_label(load_decisive_games())
    table = residual_table(games, predicted_white_win(games))
    table.to_csv(FOLDER / TABLE_CSV)
    plot_residuals(table, FOLDER / FIGURE_PNG)
    print(table.round(3).to_string())
    print(f'\n{table["excludes_zero"].sum()} of {len(table)} families have '
          f'a CI that excludes 0; {table["significant_holm"].sum()} remain '
          f'significant after Holm correction. Saved to {FOLDER}')


if __name__ == '__main__':
    main()
