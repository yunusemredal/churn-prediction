"""Leakage and window tests.

    python -m pytest v2 -q

Assertions compare booleans only, so a failure never dumps data rows or IDs.
"""
import numpy as np
import pandas as pd
import pytest

import build_players as bp

COUNTERS = ['session_count', 'lifetime_session_count']
D = 24 * bp.HOUR


def event(pid, kind, sec, **over):
    row = dict(player_id=pid, activity_kind=kind, sec_since_install=sec,
               event_day=sec // D, event_hour_utc=(sec % D) // bp.HOUR,
               install_day=0, install_hour_utc=0, session_count=1, lifetime_session_count=1,
               sec_last_session_to_event=0, is_organic=1, device_type='phone',
               connection_type='wifi', att_status=3, tracking_limited=0,
               country='aa', language='aa', timezone='UTC+0000')
    return row | over


def synthetic():
    rows = [
        event('a', 'install', 0), event('a', 'session', D - 1), event('a', 'session', D),
        event('b', 'install', 0), event('b', 'session', 3 * D - 1),
        event('c', 'install', 0), event('c', 'session', 3 * D),
        event('d', 'install', 0), event('d', 'install_update', D + 5), event('d', 'reattribution', D + 6),
    ]
    return pd.DataFrame(rows)


def real():
    path = bp.DATA / 'events_anon.csv'
    if not path.exists():
        pytest.skip('anonymised data is not on this machine')
    return bp.load_events(path)


def tamper(events):
    """Change everything the features must not depend on."""
    rng = np.random.default_rng(0)
    out = events[events.sec_since_install < D].copy()  # drop label window and later
    for col in [*COUNTERS, 'sec_last_session_to_event']:
        out[col] = rng.integers(1000, 10_000, len(out))
    return out


def independent_of_future(builder, events, ids):
    return builder(events, ids).equals(builder(tamper(events), ids))


@pytest.mark.parametrize('source', [synthetic, real])
def test_features_ignore_label_window_and_counters(source):
    events = source()
    ids = events.player_id.unique()
    same = independent_of_future(bp.build_features, events, ids)
    assert same


@pytest.mark.parametrize('leak', ['session_count', 'lifetime_session_count', 'future_rows'])
def test_leak_check_catches_a_leaky_builder(leak):
    """Negative control: the check above must fail when something does leak."""
    def leaky(events, ids):
        X = bp.build_features(events, ids)
        by = events.groupby('player_id')
        X['leak'] = by.size() if leak == 'future_rows' else by[leak].max()
        return X

    events = synthetic()
    same = independent_of_future(leaky, events, events.player_id.unique())
    assert not same


def test_feature_columns_are_the_allow_list():
    events = synthetic()
    X = bp.build_features(events, events.player_id.unique())
    exact = list(X.columns) == bp.FEATURES
    assert exact
    banned = {*COUNTERS, 'sec_last_session_to_event', 'last_session_time', 'churn', 'player_id'}
    clean = banned.isdisjoint(X.columns)
    assert clean


def test_window_boundaries():
    events = synthetic()
    ids = ['a', 'b', 'c', 'd']
    assert bp.build_labels(events, ids).tolist() == [0, 0, 1, 1]
    # install counts as a session; D-1 is inside D1, D is not
    assert bp.build_features(events, ids).d1_session_count.tolist() == [2, 1, 1, 1]


def test_eligibility_and_gap_flag():
    rows = []
    for h in range(0, 201):
        if h != 100:  # one empty hour inside the coverage
            rows.append(event('filler', 'session', h * bp.HOUR))
    for pid, day, hour in [('ok', 0, 1), ('gap', 2, 0), ('late', 6, 0)]:
        rows.append(event(pid, 'install', 0, install_day=day, install_hour_utc=hour))
    rows.append(event('old', 'install', 0, install_day=-5))
    status = bp.eligibility(pd.DataFrame(rows))
    assert status.status[['ok', 'gap', 'late', 'old']].tolist() == [
        'eligible', 'eligible', 'censored', 'installed_before_coverage']
    assert status.gap_in_label_window[['ok', 'gap']].tolist() == [False, True]


def test_local_hour_fallback():
    assert bp.utc_offset_minutes('UTC-0530') == -330
    assert bp.utc_offset_minutes('OTHER') == 0
