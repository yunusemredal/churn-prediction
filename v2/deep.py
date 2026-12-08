"""Small Transformers for early churn: FT-Transformer (player table) and event-sequence model.

    python v2/deep.py

Evaluation is the one in train.py (same folds, same threshold rule, same references).
Both models are scikit-learn estimators, so everything is fitted on the training part only:
vocabularies, scaling, and the validation split used for early stopping.
Only aggregates are printed.
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn

import build_players as bp
import train

SEED = train.SEED
D_MODEL, HEADS, LAYERS = 32, 4, 2
DAY = 24 * bp.HOUR
EVENT_CATS = ['activity_kind', 'connection_type']
STEP_FIELDS = ['present', *EVENT_CATS, 't', 'gap', 'hour_sin', 'hour_cos']
STEP_NUMERIC = ['t', 'gap', 'hour_sin', 'hour_cos']


def sequences(events, player_ids):
    """One row per player: the [0h, 24h) events as padded steps, flattened to columns."""
    columns = ['player_id', *EVENT_CATS, 'sec_since_install', 'event_hour_utc', 'timezone']
    obs = events.loc[(events.sec_since_install < DAY) & events.player_id.isin(player_ids), columns]
    obs = obs.sort_values(['player_id', 'sec_since_install', 'activity_kind'], kind='stable').copy()
    obs['step'] = obs.groupby('player_id').cumcount()
    hour = [((h * 60 + bp.utc_offset_minutes(z)) / 60) % 24
            for h, z in zip(obs.event_hour_utc, obs.timezone)]
    obs['hour_sin'] = np.sin(2 * np.pi * np.array(hour) / 24)
    obs['hour_cos'] = np.cos(2 * np.pi * np.array(hour) / 24)
    obs['t'] = obs.sec_since_install / DAY
    obs['gap'] = obs.groupby('player_id').t.diff().fillna(0)
    obs['present'] = 1
    wide = obs.set_index(['player_id', 'step'])[STEP_FIELDS].unstack('step')
    wide = wide.reorder_levels([1, 0], axis=1)
    steps = range(obs.step.max() + 1)
    wide = wide.reindex(columns=pd.MultiIndex.from_product([steps, STEP_FIELDS]))
    wide.columns = [f'{s}:{f}' for s, f in wide.columns]
    for col in wide.columns:  # padding
        wide[col] = wide[col].fillna('' if col.split(':')[1] in EVENT_CATS else 0)
    return wide.sort_index()


def encoder():
    layer = nn.TransformerEncoderLayer(D_MODEL, HEADS, dim_feedforward=2 * D_MODEL, dropout=0.2,
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)


def head():
    return nn.Sequential(nn.LayerNorm(D_MODEL), nn.ReLU(), nn.Linear(D_MODEL, 1))


class FTNet(nn.Module):
    """Every feature becomes one token; a CLS token reads them."""

    def __init__(self, n_numeric, cardinalities):
        super().__init__()
        self.num_w = nn.Parameter(torch.randn(n_numeric, D_MODEL) * 0.1)
        self.num_b = nn.Parameter(torch.randn(n_numeric, D_MODEL) * 0.1)
        self.cats = nn.ModuleList(nn.Embedding(n, D_MODEL) for n in cardinalities)
        self.cls = nn.Parameter(torch.randn(1, 1, D_MODEL) * 0.1)
        self.encoder, self.head = encoder(), head()

    def forward(self, num, cat):
        tokens = [self.cls.expand(len(num), -1, -1), num.unsqueeze(-1) * self.num_w + self.num_b]
        tokens.append(torch.stack([e(cat[:, i]) for i, e in enumerate(self.cats)], dim=1))
        return self.head(self.encoder(torch.cat(tokens, dim=1))[:, 0]).squeeze(-1)


class SeqNet(nn.Module):
    """CLS + one token per event, learned positions, padding masked out of attention."""

    def __init__(self, length, cardinalities):
        super().__init__()
        self.num = nn.Linear(len(STEP_NUMERIC), D_MODEL)
        self.cats = nn.ModuleList(nn.Embedding(n, D_MODEL) for n in cardinalities)
        self.pos = nn.Parameter(torch.randn(1, length, D_MODEL) * 0.1)
        self.cls = nn.Parameter(torch.randn(1, 1, D_MODEL) * 0.1)
        self.encoder, self.head = encoder(), head()

    def forward(self, num, cat, pad):
        x = self.num(num) + self.pos
        for i, embedding in enumerate(self.cats):
            x = x + embedding(cat[:, :, i])
        x = torch.cat([self.cls.expand(len(num), -1, -1), x], dim=1)
        mask = torch.cat([torch.zeros(len(num), 1, dtype=torch.bool), pad], dim=1)
        return self.head(self.encoder(x, src_key_padding_mask=mask)[:, 0]).squeeze(-1)


def codes(values, vocabulary):
    """Index 0 is reserved for values not seen in the fitted part."""
    return np.array([vocabulary.get(v, 0) for v in values], dtype=np.int64)


def vocabulary(values):
    return {v: i for i, v in enumerate(sorted(set(values), key=str), 1)}


class TorchClassifier(ClassifierMixin, BaseEstimator):
    """Training loop shared by both models: AdamW, early stopping on a held-out 15 %."""

    def __init__(self, max_epochs=100, patience=10, lr=1e-3, batch_size=64):
        self.max_epochs = max_epochs
        self.patience = patience
        self.lr = lr
        self.batch_size = batch_size

    def fit(self, X, y):
        torch.manual_seed(SEED)
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        fit_idx, val_idx = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y,
                                            random_state=SEED)
        self._prepare(X.iloc[fit_idx])
        inputs, target = self._tensors(X), torch.tensor(y, dtype=torch.float32)
        net = self._network()
        optimiser = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()
        order = torch.Generator().manual_seed(SEED)
        best, best_state, waited = np.inf, None, 0
        for epoch in range(self.max_epochs):
            net.train()
            for batch in torch.randperm(len(fit_idx), generator=order).split(self.batch_size):
                i = torch.as_tensor(fit_idx)[batch]
                optimiser.zero_grad()
                loss_fn(net(*(t[i] for t in inputs)), target[i]).backward()
                optimiser.step()
            net.eval()
            with torch.no_grad():
                val = loss_fn(net(*(t[val_idx] for t in inputs)), target[val_idx]).item()
            if val < best - 1e-4:
                best, best_state, waited = val, copy.deepcopy(net.state_dict()), 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net_, self.epochs_ = net.eval(), epoch + 1
        return self

    def decision_function(self, X):
        with torch.no_grad():
            return self.net_(*self._tensors(X)).numpy()

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


class FTTransformer(TorchClassifier):
    def _prepare(self, X):
        numbers = X[train.NUMERIC].to_numpy(np.float32)
        self.mean_, self.std_ = numbers.mean(0), numbers.std(0) + 1e-8
        self.vocab_ = {c: vocabulary(X[c]) for c in train.CATEGORICAL}

    def _tensors(self, X):
        numbers = (X[train.NUMERIC].to_numpy(np.float32) - self.mean_) / self.std_
        cats = np.stack([codes(X[c], self.vocab_[c]) for c in train.CATEGORICAL], axis=1)
        return torch.from_numpy(numbers), torch.from_numpy(cats)

    def _network(self):
        return FTNet(len(train.NUMERIC), [len(v) + 1 for v in self.vocab_.values()])


class SequenceTransformer(TorchClassifier):
    @staticmethod
    def _cube(X, fields):
        length = X.shape[1] // len(STEP_FIELDS)
        return np.stack([X[[f'{s}:{f}' for f in fields]].to_numpy() for s in range(length)], axis=1)

    def _prepare(self, X):
        present = self._cube(X, ['present'])[:, :, 0].astype(bool)
        self.length_ = present.shape[1]
        numbers = self._cube(X, STEP_NUMERIC).astype(np.float32)[present]
        self.mean_, self.std_ = numbers.mean(0), numbers.std(0) + 1e-8
        cats = self._cube(X, EVENT_CATS)[present]
        self.vocab_ = [vocabulary(cats[:, i]) for i in range(len(EVENT_CATS))]

    def _tensors(self, X):
        present = self._cube(X, ['present'])[:, :, 0].astype(bool)
        numbers = (self._cube(X, STEP_NUMERIC).astype(np.float32) - self.mean_) / self.std_
        numbers[~present] = 0
        raw = self._cube(X, EVENT_CATS)
        cats = np.stack([codes(raw[:, :, i].ravel(), v).reshape(present.shape)
                         for i, v in enumerate(self.vocab_)], axis=2)
        return (torch.from_numpy(numbers.astype(np.float32)), torch.from_numpy(cats),
                torch.from_numpy(~present))

    def _network(self):
        return SeqNet(self.length_, [len(v) + 1 for v in self.vocab_])


def main():
    torch.set_num_threads(4)
    events = bp.load_events()
    table = bp.build_table(events)
    y = table.churn.to_numpy()
    X_table = table[bp.FEATURES]
    X_seq = sequences(events, table.index)
    assert X_seq.index.equals(table.index)
    install_day = events.groupby('player_id').install_day.first().reindex(table.index).to_numpy()
    header = '| model | ROC-AUC | PR-AUC churn | PR-AUC retained | macro-F1 |\n|---|---|---|---|---|'
    out = []

    def emit(text=''):
        print(text, flush=True)
        out.append(text)
        (train.OUT / 'metrics_transformers.md').write_text('\n'.join(out) + '\n', encoding='utf-8')

    length = X_seq[[c for c in X_seq if c.endswith(':present')]].sum(axis=1).astype(int)
    emit(f'## Sequence length ([0h, 24h) events per player), n={len(length)}')
    emit(f'min {length.min()}, median {length.median():.0f}, mean {length.mean():.2f}, '
         f'p90 {length.quantile(.9):.0f}, max {length.max()}')
    emit('players per length: ' + str(length.value_counts().sort_index().to_dict()))

    reference = train.models()
    runs = {
        train.MAJORITY: (reference[train.MAJORITY], X_table),
        train.SESSIONS_ONLY: (reference[train.SESSIONS_ONLY], X_table),
        'FT-Transformer': (Pipeline([('model', FTTransformer())]), X_table),
        'Event-sequence Transformer': (Pipeline([('model', SequenceTransformer())]), X_seq),
    }
    emit(f'\n## Main: n={len(y)}, churn rate {y.mean():.3f}, 5x5 CV, seed {SEED}')
    emit(header)
    results = {}
    for name, (model, X) in runs.items():
        results[name] = train.cross_validate(model, X, y)
        emit(f'| {name} | {train.line(results[name][0])} |')

    emit('\n## Confusion matrices (mean over repeats): retained->retained, retained->churn, '
         'churn->retained, churn->churn')
    for name, (_, cm, _) in results.items():
        emit(f'{name}: ' + ', '.join(f'{v:.1f}' for v in cm.ravel()))

    emit(f'\n## Paired difference vs "{train.SESSIONS_ONLY}" (same 25 folds)')
    for name in ('FT-Transformer', 'Event-sequence Transformer'):
        for key in ('roc_auc', 'pr_auc', 'macro_f1'):
            d = results[name][0][key] - results[train.SESSIONS_ONLY][0][key]
            emit(f'{name} {key}: {d.mean():+.3f} ± {d.std():.3f}, higher in {(d > 0).sum()}/25 folds')

    test, cut = train.temporal_split(install_day)
    emit(f'\n## Temporal split: train install_day < {cut} (n={(~test).sum()}), test >= {cut} (n={test.sum()})')
    emit(header)
    for name, (model, X) in runs.items():
        s, pred = train.fit_predict(model, X[~test], y[~test], X[test])
        emit(f'| {name} | {train.line(train.metrics(y[test], s, pred), std=False)} |')

    shuffled = np.random.default_rng(SEED).permutation(y)
    m, _, _ = train.cross_validate(runs['FT-Transformer'][0], X_table, shuffled)
    emit(f'\n## Sanity: shuffled labels, FT-Transformer: ROC-AUC {m["roc_auc"].mean():.3f} ± {m["roc_auc"].std():.3f}')

    n_params = {n: sum(p.numel() for p in runs[n][0].fit(runs[n][1], y)[-1].net_.parameters())
                for n in ('FT-Transformer', 'Event-sequence Transformer')}
    emit(f'\ntrainable parameters: {n_params}')


if __name__ == '__main__':
    main()
