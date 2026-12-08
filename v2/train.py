"""Train and evaluate the early-churn models.

    python v2/train.py

Main experiment: all eligible players, 5x5 repeated stratified CV.
All preprocessing (and SMOTE) lives inside the pipeline, so it is fitted on training folds only.
The decision threshold is chosen by an inner CV on the training fold (maximising macro-F1).
Positive class is churn = 1. Only aggregates are printed or plotted.
"""
import warnings
from pathlib import Path

import matplotlib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

import build_players as bp

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
OUT = Path(__file__).parent.parent / 'results' / 'v2'
NUMERIC = ['d1_session_count', 'install_hour_local']
CATEGORICAL = [c for c in bp.FEATURES if c not in NUMERIC]
MAJORITY = 'Majority class'
SESSIONS_ONLY = 'LogReg, session count only'
BASELINES = (MAJORITY, SESSIONS_ONLY)


def preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    return ColumnTransformer(
        [('num', StandardScaler(), numeric),
         ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical)],
        remainder='drop')


def pipeline(model, smote=False, **columns):
    steps = [('prep', preprocessor(**columns))]
    if smote:
        steps.append(('smote', SMOTE(random_state=SEED)))
    return Pipeline([*steps, ('model', model)])


def models():
    """name -> pipeline. Hyperparameters are fixed up front; nothing is tuned on the results."""
    out = {
        MAJORITY: pipeline(DummyClassifier(strategy='most_frequent')),
        SESSIONS_ONLY: pipeline(LogisticRegression(), numeric=['d1_session_count'], categorical=[]),
    }
    families = {
        'LogReg': lambda **kw: LogisticRegression(max_iter=2000, **kw),
        'SVM (RBF)': lambda **kw: SVC(**kw),
        'Random Forest': lambda **kw: RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, random_state=SEED, n_jobs=-1, **kw),
    }
    for name, make in families.items():
        out[f'{name}, plain'] = pipeline(make())
        out[f'{name}, class weight'] = pipeline(make(class_weight='balanced'))
        out[f'{name}, SMOTE'] = pipeline(make(), smote=True)
    for label, smote in (('plain', False), ('SMOTE', True)):  # MLP has no class_weight
        out[f'MLP (16), {label}'] = pipeline(
            MLPClassifier(hidden_layer_sizes=(16,), alpha=0.01, max_iter=2000, random_state=SEED),
            smote=smote)
    return out


def score_method(model):
    return 'decision_function' if hasattr(model[-1], 'decision_function') else 'predict_proba'


def scores(model, X):
    out = getattr(model, score_method(model))(X)
    return out if out.ndim == 1 else out[:, 1]


def best_threshold(y, s):
    cuts = np.unique(s)
    if len(cuts) < 2:
        return cuts[0]
    cuts = (cuts[:-1] + cuts[1:]) / 2
    return max(cuts, key=lambda t: f1_score(y, s > t, average='macro'))


def fit_predict(model, X_train, y_train, X_test):
    """Return (test scores, test predictions). Nothing about the test part is used to fit."""
    if isinstance(model[-1], DummyClassifier):
        model.fit(X_train, y_train)
        return scores(model, X_test), model.predict(X_test)
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(model, X_train, y_train, cv=inner, method=score_method(model))
    oof = oof if oof.ndim == 1 else oof[:, 1]
    threshold = best_threshold(y_train, oof)
    model.fit(X_train, y_train)
    s = scores(model, X_test)
    return s, (s > threshold).astype(int)


def metrics(y, s, pred):
    return {'roc_auc': roc_auc_score(y, s),
            'pr_auc': average_precision_score(y, s),
            'pr_auc_retained': average_precision_score(1 - y, -s),
            'macro_f1': f1_score(y, pred, average='macro')}


def cross_validate(model, X, y, repeats=5):
    """Per-fold metrics, confusion matrix averaged over repeats, and per-fold curves."""
    folds, curves, cm = [], [], np.zeros((2, 2))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    for train, test in cv.split(X, y):
        s, pred = fit_predict(model, X.iloc[train], y[train], X.iloc[test])
        folds.append(metrics(y[test], s, pred))
        curves.append((y[test], s))
        cm += confusion_matrix(y[test], pred, labels=[0, 1])
    return {k: np.array([f[k] for f in folds]) for k in folds[0]}, cm / repeats, curves


def temporal_split(install_day, share=0.2):
    """Boolean test mask: the latest install days, as close to `share` of players as days allow."""
    days = np.unique(install_day)
    cut = min(days[1:], key=lambda d: abs((install_day >= d).mean() - share))
    return install_day >= cut, cut


# --- plots ---------------------------------------------------------------------------------

BLUE, GRAY, INK, GRID = '#2a78d6', '#8a8984', '#0b0b0b', '#e4e3df'


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_comparison(results, prevalence):
    names = list(results)
    fig, axes = plt.subplots(1, 3, figsize=(13, 6), sharey=True)
    panels = [('roc_auc', 'ROC-AUC', 0.5), ('pr_auc', 'PR-AUC (churn)', prevalence),
              ('macro_f1', 'Macro-F1', None)]
    for ax, (key, title, chance) in zip(axes, panels):
        for i, name in enumerate(names):
            v = results[name][0][key]
            ax.errorbar(v.mean(), i, xerr=v.std(), fmt='o', markersize=7, linewidth=2,
                        color=GRAY if name in BASELINES else BLUE)
        if chance is not None:
            ax.axvline(chance, color=INK, linewidth=1, linestyle='--')
            title += f'  (no-skill {chance:.2f})'
        ax.set_title(title, fontsize=11)
        style(ax)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    fig.suptitle('Early churn: mean ± std over 25 folds (gray = reference models)')
    fig.tight_layout()
    fig.savefig(OUT / 'model_comparison.png', dpi=150)
    plt.close(fig)


def plot_curves(results, best, prevalence):
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(11, 5))
    grid = np.linspace(0, 1, 101)
    for name, color in ((best, BLUE), (SESSIONS_ONLY, GRAY)):
        tpr, prec = [], []
        for y, s in results[name][2]:
            f, t, _ = roc_curve(y, s)
            tpr.append(np.interp(grid, f, t))
            p, r, _ = precision_recall_curve(y, s)
            # Step interpolation over real thresholds only (drops sklearn's artificial (0, 1) end):
            # linear interpolation would invent precision for models with few distinct scores.
            r, p = r[:-1][::-1], p[:-1][::-1]
            prec.append(p[np.searchsorted(r, grid)])
        roc.plot(grid, np.mean(tpr, axis=0), color=color, linewidth=2, label=name)
        pr.plot(grid, np.mean(prec, axis=0), color=color, linewidth=2, label=name)
    roc.plot([0, 1], [0, 1], color=INK, linewidth=1, linestyle='--', label='No skill')
    pr.axhline(prevalence, color=INK, linewidth=1, linestyle='--', label='No skill')
    roc.set(title='ROC (mean of 25 folds)', xlabel='False positive rate', ylabel='True positive rate')
    pr.set(title='Precision-recall, churn (mean of 25 folds)', xlabel='Recall', ylabel='Precision',
           ylim=(0, 1.02))
    for ax in (roc, pr):
        style(ax)
        ax.legend(frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig(OUT / 'roc_pr_curves.png', dpi=150)
    plt.close(fig)


def plot_confusions(results):
    names = list(results)
    cols = 5
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.2 * rows))
    for ax in axes.flat:
        ax.axis('off')
    for ax, name in zip(axes.flat, names):
        cm = results[name][1]
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.axis('on')
        ax.imshow(share, cmap='Blues', vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cm[i, j]:.0f}\n{share[i, j]:.0%}', ha='center', va='center',
                        color='white' if share[i, j] > 0.55 else INK, fontsize=9)
        ax.set_xticks([0, 1], ['retained', 'churn'])
        ax.set_yticks([0, 1], ['retained', 'churn'])
        ax.set_title(name, fontsize=9)
        ax.set_xlabel('predicted', fontsize=8)
        ax.set_ylabel('actual', fontsize=8)
    fig.suptitle('Out-of-fold confusion matrices, averaged over 5 repeats (row %)')
    fig.tight_layout()
    fig.savefig(OUT / 'confusion_matrices.png', dpi=150)
    plt.close(fig)


# --- run -----------------------------------------------------------------------------------

def line(m, std=True):
    keys = ('roc_auc', 'pr_auc', 'pr_auc_retained', 'macro_f1')
    if std:
        return ' | '.join(f'{m[k].mean():.3f} ± {m[k].std():.3f}' for k in keys)
    return ' | '.join(f'{m[k]:.3f}' for k in keys)


def main():
    warnings.simplefilter('error', ConvergenceWarning)  # fail loudly instead of reporting a bad fit
    OUT.mkdir(parents=True, exist_ok=True)
    events = bp.load_events()
    table = bp.build_table(events)
    X, y = table[bp.FEATURES], table.churn.to_numpy()
    install_day = events.groupby('player_id').install_day.first().reindex(table.index).to_numpy()
    header = '| model | ROC-AUC | PR-AUC churn | PR-AUC retained | macro-F1 |\n|---|---|---|---|---|'
    out = []

    def emit(text=''):
        print(text, flush=True)
        out.append(text)

    results = {}
    emit(f'## Main: n={len(y)}, churn rate {y.mean():.3f} (PR-AUC no-skill: churn {y.mean():.3f}, '
         f'retained {1 - y.mean():.3f}), 5x5 CV, seed {SEED}')
    emit(header)
    for name, model in models().items():
        results[name] = cross_validate(model, X, y)
        emit(f'| {name} | {line(results[name][0])} |')

    emit('\n## Confusion matrices (mean over repeats): retained->retained, retained->churn, '
         'churn->retained, churn->churn')
    for name, (_, cm, _) in results.items():
        emit(f'{name}: ' + ', '.join(f'{v:.1f}' for v in cm.ravel()))

    reference = results[SESSIONS_ONLY][0]['roc_auc']
    emit(f'\n## Paired ROC-AUC difference vs "{SESSIONS_ONLY}" (same 25 folds)')
    for name, (m, _, _) in results.items():
        if name not in BASELINES:
            d = m['roc_auc'] - reference
            emit(f'{name}: {d.mean():+.3f} ± {d.std():.3f}, higher in {(d > 0).sum()}/25 folds')

    best = max((n for n in results if n not in BASELINES), key=lambda n: results[n][0]['roc_auc'].mean())
    emit(f'\nhighest mean ROC-AUC (picked after seeing the main results): {best}')

    keep = ~table.gap_in_label_window.to_numpy()
    emit(f'\n## Sensitivity: empty-hour players removed, n={keep.sum()}, churn rate {y[keep].mean():.3f}')
    emit(header)
    for name in (*BASELINES, best):
        m, _, _ = cross_validate(models()[name], X[keep], y[keep])
        emit(f'| {name} | {line(m)} |')

    test, cut = temporal_split(install_day)
    emit(f'\n## Temporal split: train install_day < {cut} (n={(~test).sum()}, churn {y[~test].mean():.3f}), '
         f'test >= {cut} (n={test.sum()}, churn {y[test].mean():.3f})')
    emit(header)
    for name, model in models().items():
        s, pred = fit_predict(model, X[~test], y[~test], X[test])
        emit(f'| {name} | {line(metrics(y[test], s, pred), std=False)} |')

    shuffled = np.random.default_rng(SEED).permutation(y)
    m, _, _ = cross_validate(models()[best], X, shuffled)
    emit(f'\n## Sanity: shuffled labels, {best}: ROC-AUC {m["roc_auc"].mean():.3f} ± {m["roc_auc"].std():.3f}')

    plot_comparison(results, y.mean())
    plot_curves(results, best, y.mean())
    plot_confusions(results)
    (OUT / 'metrics.md').write_text('\n'.join(out) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
