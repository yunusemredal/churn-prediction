"""Leakage and masking tests for the Transformer models."""
import numpy as np
import pytest
import torch

import deep
import forecast
from test_build_players import D, real, synthetic, tamper


@pytest.mark.parametrize('source', [synthetic, real])
def test_sequences_ignore_label_window_and_counters(source):
    events = source()
    ids = events.player_id.unique()
    same = deep.sequences(events, ids).equals(deep.sequences(tamper(events), ids))
    assert same


def test_sequence_holds_only_first_day_events():
    X = deep.sequences(synthetic(), ['a', 'b'])
    lengths = X[[c for c in X if c.endswith(':present')]].sum(axis=1).tolist()
    assert lengths == [2, 1]
    assert X[[c for c in X if c.endswith(':t')]].to_numpy().max() < D / deep.DAY


def test_padding_does_not_change_the_output():
    torch.manual_seed(0)
    net = deep.SeqNet(4, [3, 3]).eval()
    num, cat = torch.randn(2, 4, 4), torch.ones(2, 4, 2, dtype=torch.long)
    pad = torch.tensor([[False, False, True, True]] * 2)
    other_num, other_cat = num.clone(), cat.clone()
    other_num[:, 2:], other_cat[:, 2:] = 99.0, 2
    with torch.no_grad():
        assert torch.allclose(net(num, cat, pad), net(other_num, other_cat, pad))


def test_forecast_windows_do_not_cross_the_split():
    series = np.arange(300, dtype=np.float32)
    past, future = forecast.windows(series, 240, 300)
    assert future.min() == 240 and past[0].max() == 239
    _, train_future = forecast.windows(series, 0, 240)
    assert train_future.max() == 239
