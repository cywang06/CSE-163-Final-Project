"""
Model comparison for RQ3: does opening family improve winner prediction
beyond player ratings?

For each model type (logistic regression, decision tree, random forest)
we train a ratings-only version and a ratings + opening version on the
same training games, tune each with cross-validation on the training
games only, and evaluate both on the same test games. We report
accuracy, precision, recall and F1 with bootstrap 95% CIs, and compare
the two versions with an exact McNemar test (Holm-corrected across the
three model types).

This is done twice: on the player-disjoint split (main result) and on a
random split by game (to see whether repeated players inflate scores).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from rq3_features import add_label, build_features
from rq3_split import (SEED, TEST_FRAC, load_decisive_games,
                       player_disjoint_split)

CV_FOLDS = 5
N_BOOTSTRAP = 1000
CONFIDENCE = 0.95
ALPHA = 0.05
RANDOM_TEST_SIZE = 0.2
MAX_ITER = 1000
RESULTS_CSV = 'rq3_results.csv'
MCNEMAR_CSV = 'rq3_mcnemar.csv'
IMPORTANCE_CSV = 'rq3_feature_importance.csv'
FIGURE_PNG = 'rq3_accuracy_ci.png'
FEATURE_SETS = {'ratings only': False, 'ratings + opening': True}
METRICS = {'accuracy': accuracy_score, 'precision': precision_score,
           'recall': recall_score, 'f1': f1_score}


def model_grids() -> dict:
    """
    Returns {model name: (untrained model, hyperparameter grid)} for the
    three model types. Logistic regression is scaled first because the
    rating columns are much larger than the 0/1 opening columns.
    """
    logistic = make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=MAX_ITER))
    return {
        'logistic regression': (
            logistic, {'logisticregression__C': [0.01, 0.1, 1, 10]}),
        'decision tree': (
            DecisionTreeClassifier(random_state=SEED),
            {'max_depth': [3, 5, 8, None],
             'min_samples_leaf': [1, 20, 50]}),
        'random forest': (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {'n_estimators': [100, 300], 'max_depth': [5, 10, None],
             'min_samples_leaf': [1, 20]}),
    }


def tune(model, grid: dict, X_train: pd.DataFrame, y_train: pd.Series):
    """
    Picks hyperparameters by 5-fold cross-validated accuracy on the
    training games only, then refits on all training games. Returns the
    fitted search object (best_estimator_, best_params_).
    """
    folds = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    search = GridSearchCV(model, grid, cv=folds, scoring='accuracy',
                          n_jobs=-1)
    search.fit(X_train, y_train)
    return search


def bootstrap_ci(y_true: np.ndarray, pred: np.ndarray, metric,
                 n_boot: int = N_BOOTSTRAP, seed: int = SEED,
                 confidence: float = CONFIDENCE) -> tuple:
    """
    Returns a percentile bootstrap CI (low, high) for metric(y_true,
    pred), resampling test games with replacement.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(metric(y_true[idx], pred[idx]))
    tail = (1 - confidence) / 2 * 100
    return (np.percentile(scores, tail), np.percentile(scores, 100 - tail))


def bootstrap_diff_ci(y_true: np.ndarray, pred_a: np.ndarray,
                      pred_b: np.ndarray, n_boot: int = N_BOOTSTRAP,
                      seed: int = SEED,
                      confidence: float = CONFIDENCE) -> tuple:
    """
    Returns a paired bootstrap CI (low, high) for accuracy(pred_b) -
    accuracy(pred_a): both models are scored on the same resampled
    games each time.
    """
    rng = np.random.default_rng(seed)
    correct_a = (pred_a == y_true).astype(float)
    correct_b = (pred_b == y_true).astype(float)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(correct_b[idx].mean() - correct_a[idx].mean())
    tail = (1 - confidence) / 2 * 100
    return (np.percentile(diffs, tail), np.percentile(diffs, 100 - tail))


def mcnemar_counts(y_true, pred_a, pred_b) -> tuple:
    """
    Returns (b, c): b = games only model B got right, c = games only
    model A got right.
    """
    right_a = np.asarray(pred_a) == np.asarray(y_true)
    right_b = np.asarray(pred_b) == np.asarray(y_true)
    return int(np.sum(right_b & ~right_a)), int(np.sum(right_a & ~right_b))


def mcnemar_exact(b: int, c: int) -> float:
    """
    Two-sided exact McNemar p-value: a binomial test of b successes out
    of b + c disagreements with p = 0.5. Returns 1.0 if the models never
    disagree.
    """
    if b + c == 0:
        return 1.0
    return binomtest(b, b + c, 0.5).pvalue


def holm(p_values: list) -> list:
    """
    Returns Holm-adjusted p-values (same order as the input), capped
    at 1.
    """
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, i in enumerate(order):
        value = min(1.0, (m - rank) * p_values[i])
        running_max = max(running_max, value)
        adjusted[i] = running_max
    return list(adjusted)


def evaluate(split_name: str, train: pd.DataFrame,
             test: pd.DataFrame) -> tuple:
    """
    Trains, tunes and evaluates every model type on both feature sets.
    Returns (results, mcnemar, forest_importance):
      results - one row per model x feature set with metrics and CIs
      mcnemar - one row per model type comparing the two feature sets
      forest_importance - random forest importances (ratings + opening)
    """
    rows, tests = [], []
    importance = None
    y_test = test['white_win'].to_numpy()
    for model_name, (model, grid) in model_grids().items():
        preds = {}
        for set_name, use_opening in FEATURE_SETS.items():
            X_train, X_test, y_train, _ = build_features(
                train, test, use_opening)
            search = tune(model, grid, X_train, y_train)
            pred = search.best_estimator_.predict(X_test)
            preds[set_name] = pred
            row = {'split': split_name, 'model': model_name,
                   'features': set_name, 'n_train': len(train),
                   'n_test': len(test), 'best_params': search.best_params_}
            for metric_name, metric in METRICS.items():
                row[metric_name] = metric(y_test, pred)
                low, high = bootstrap_ci(y_test, pred, metric)
                row[metric_name + '_low'] = low
                row[metric_name + '_high'] = high
            rows.append(row)
            if model_name == 'random forest' and use_opening:
                importance = pd.Series(
                    search.best_estimator_.feature_importances_,
                    index=X_train.columns).sort_values(ascending=False)
        base, full = preds['ratings only'], preds['ratings + opening']
        b, c = mcnemar_counts(y_test, base, full)
        low, high = bootstrap_diff_ci(y_test, base, full)
        tests.append({'split': split_name, 'model': model_name,
                      'b_only_opening_right': b, 'c_only_ratings_right': c,
                      'acc_diff': (full == y_test).mean()
                      - (base == y_test).mean(),
                      'acc_diff_low': low, 'acc_diff_high': high,
                      'p_value': mcnemar_exact(b, c)})
    tests = pd.DataFrame(tests)
    tests['p_holm'] = holm(list(tests['p_value']))
    tests['significant'] = tests['p_holm'] < ALPHA
    return pd.DataFrame(rows), tests, importance


def random_split(games: pd.DataFrame) -> tuple:
    """Returns (train, test) from a plain random split by game."""
    return train_test_split(games, test_size=RANDOM_TEST_SIZE,
                            random_state=SEED, stratify=games['white_win'])


def plot_accuracy(results: pd.DataFrame, path: str = FIGURE_PNG) -> None:
    """
    Saves a grouped bar chart of test accuracy with 95% bootstrap CIs:
    one panel per split, model types on the x-axis, one bar per feature
    set.
    """
    splits = list(results['split'].unique())
    models = list(results['model'].unique())
    width = 0.38
    fig, axes = plt.subplots(1, len(splits), figsize=(11, 4.5),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, split in zip(axes, splits):
        part = results[results['split'] == split]
        x = np.arange(len(models))
        for k, set_name in enumerate(FEATURE_SETS):
            rows = part[part['features'] == set_name].set_index('model')
            rows = rows.loc[models]
            err = [rows['accuracy'] - rows['accuracy_low'],
                   rows['accuracy_high'] - rows['accuracy']]
            ax.bar(x + (k - 0.5) * width, rows['accuracy'], width,
                   yerr=err, capsize=4, label=set_name)
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_title(f'{split} (n test = {part["n_test"].iloc[0]})')
        ax.set_ylim(0.5, 0.75)
    axes[0].set_ylabel('Test accuracy (95% bootstrap CI)')
    axes[0].legend(loc='upper left')
    fig.suptitle('Winner prediction: ratings only vs ratings + opening')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    games = add_label(load_decisive_games())

    train, test, dropped = player_disjoint_split(games, TEST_FRAC)
    print(f'Player-disjoint split: {len(train)} train, {len(test)} test, '
          f'{len(dropped)} dropped')
    res_p, mc_p, importance = evaluate('player-disjoint split', train, test)

    train_r, test_r = random_split(games)
    print(f'Random split by game: {len(train_r)} train, {len(test_r)} test')
    res_r, mc_r, _ = evaluate('random split by game', train_r, test_r)

    results = pd.concat([res_p, res_r], ignore_index=True)
    mcnemar = pd.concat([mc_p, mc_r], ignore_index=True)
    results.to_csv(RESULTS_CSV, index=False)
    mcnemar.to_csv(MCNEMAR_CSV, index=False)
    importance.to_csv(IMPORTANCE_CSV, header=['importance'])
    plot_accuracy(results)

    pd.set_option('display.width', 200)
    print('\nTest metrics:')
    print(results[['split', 'model', 'features', 'accuracy', 'accuracy_low',
                   'accuracy_high', 'f1']].round(3).to_string(index=False))
    print('\nMcNemar (ratings only vs ratings + opening):')
    print(mcnemar.round(4).to_string(index=False))
    opening_total = importance[
        importance.index.str.startswith('opening_')].sum()
    print('\nRandom forest importance (player-disjoint, ratings + opening):')
    print(importance.head(8).round(3).to_string())
    print(f'All opening columns together: {opening_total:.3f}')


if __name__ == '__main__':
    main()
