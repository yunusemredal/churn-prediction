"""Evaluation hygiene tests on synthetic data."""
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline

import build_players as bp
import train


def synthetic(n=200):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({c: rng.choice(['a', 'b'], n) for c in bp.FEATURES})
    for c in train.NUMERIC:
        X[c] = rng.integers(0, 10, n)
    return X[bp.FEATURES], rng.integers(0, 2, n)


def test_every_model_preprocesses_inside_the_pipeline():
    for name, model in train.models().items():
        assert isinstance(model, Pipeline) and model.steps[0][0] == 'prep', name
        assert ('smote' in model.named_steps) == name.endswith('SMOTE'), name


def test_test_rows_do_not_influence_fit_or_threshold():
    X, y = synthetic()
    model = train.models()['LogReg, SMOTE']
    alone = train.fit_predict(model, X[:150], y[:150], X[150:160])
    odd = X[160:].assign(country='unseen', d1_session_count=10_000)
    mixed = train.fit_predict(model, X[:150], y[:150], pd.concat([X[150:160], odd]))
    assert np.allclose(alone[0], mixed[0][:10])
    assert (alone[1] == mixed[1][:10]).all()


def test_temporal_split_keeps_days_apart():
    days = np.repeat(np.arange(10), 10)
    test, cut = train.temporal_split(days)
    assert cut == 8 and test.mean() == 0.2
    assert days[~test].max() < days[test].min()
