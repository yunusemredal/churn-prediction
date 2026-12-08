"""Side experiment, NOT a churn result: forecast hourly session volume for the next 24 hours.

    python v2/forecast.py

Series: `install` + `session` records per hour over the continuous export window.
Model: a small PatchTST. Reference: the same hour yesterday. Split is temporal.
"""
import copy

import numpy as np
import torch
from torch import nn

import build_players as bp
import deep
import train

LOOKBACK, HORIZON, PATCH, STRIDE = 168, 24, 24, 12


def hourly_series(events):
    first, last, _ = bp.coverage(events)
    hours = bp.hour_index(events.event_day, events.event_hour_utc)
    counts = hours[events.activity_kind.isin(bp.SESSION_KINDS)].value_counts()
    return counts.reindex(range(first, last + 1), fill_value=0).to_numpy(np.float32)


class PatchTST(nn.Module):
    def __init__(self):
        super().__init__()
        n = (LOOKBACK - PATCH) // STRIDE + 1
        self.embed = nn.Linear(PATCH, deep.D_MODEL)
        self.pos = nn.Parameter(torch.randn(1, n, deep.D_MODEL) * 0.1)
        self.encoder = deep.encoder()
        self.head = nn.Linear(n * deep.D_MODEL, HORIZON)

    def forward(self, x):
        mean, std = x.mean(1, keepdim=True), x.std(1, keepdim=True) + 1e-5  # per-window normalisation
        patches = ((x - mean) / std).unfold(1, PATCH, STRIDE)
        h = self.encoder(self.embed(patches) + self.pos)
        return self.head(h.flatten(1)) * std + mean


def windows(series, start, end):
    """All (past, next 24 h) pairs whose targets lie entirely in [start, end)."""
    origins = range(max(start, LOOKBACK), end - HORIZON + 1)
    past = np.stack([series[t - LOOKBACK:t] for t in origins])
    future = np.stack([series[t:t + HORIZON] for t in origins])
    return torch.from_numpy(past), torch.from_numpy(future)


def fit(series, val_start, test_start, max_epochs=200, patience=20):
    torch.manual_seed(train.SEED)
    x, y = windows(series, 0, val_start)
    vx, vy = windows(series, val_start, test_start)
    net, loss_fn = PatchTST(), nn.L1Loss()
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, state, waited = np.inf, None, 0
    for _ in range(max_epochs):
        net.train()
        for batch in torch.randperm(len(x)).split(32):
            optimiser.zero_grad()
            loss_fn(net(x[batch]), y[batch]).backward()
            optimiser.step()
        net.eval()
        with torch.no_grad():
            val = loss_fn(net(vx), vy).item()
        if val < best - 1e-4:
            best, state, waited = val, copy.deepcopy(net.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break
    net.load_state_dict(state)
    return net.eval(), len(x), len(vx)


def errors(pred, actual):
    d = (pred - actual).numpy()
    return f'{np.abs(d).mean():.2f} | {np.sqrt((d ** 2).mean()):.2f}'


def main():
    torch.set_num_threads(4)
    series = hourly_series(bp.load_events())
    n = len(series)
    val_start, test_start = int(n * 0.7), int(n * 0.8)
    net, n_train, n_val = fit(series, val_start, test_start)
    x, y = windows(series, test_start, n)
    with torch.no_grad():
        pred = net(x)
    out = [
        '## Side experiment (not churn): next-24h hourly session volume',
        f'hours {n}; test = last {n - test_start} h; windows train/val/test {n_train}/{n_val}/{len(x)}',
        f'mean sessions per hour: train {series[:val_start].mean():.2f}, test {series[test_start:].mean():.2f}',
        '| model | MAE | RMSE |', '|---|---|---|',
        f'| Same hour yesterday | {errors(x[:, -HORIZON:], y)} |',
        f'| PatchTST (small) | {errors(pred, y)} |',
    ]
    print('\n'.join(out))
    train.OUT.mkdir(parents=True, exist_ok=True)
    (train.OUT / 'metrics_forecast.md').write_text('\n'.join(out) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
