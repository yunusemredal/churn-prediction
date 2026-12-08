"""Build the one-row-per-player table for early churn (D2-D3) from the anonymised events.

    python v2/build_players.py

Observation window: [0h, 24h) after install. Label window: [24h, 72h) after install.
churn = 1 when the label window holds no `install` or `session` record.
Only aggregate counts are printed; no row or ID is ever shown.
"""
import re
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / 'data'
HOUR = 3600
OBS_END_H = 24
LABEL_END_H = 72
SESSION_KINDS = ('install', 'session')  # the install record is the first session

# Taken from the player's first record inside the observation window.
STATIC = ['is_organic', 'device_type', 'country', 'language',
          'connection_type', 'att_status', 'tracking_limited']
FEATURES = ['d1_session_count', 'install_hour_local', 'time_of_day', *STATIC]


def hour_index(day, hour):
    return day * 24 + hour


def coverage(events):
    """Return (first_hour, last_hour, empty_hours) of the continuous export window.

    The window is the longest stretch with no run of two or more empty hours;
    `empty_hours` are the isolated hours inside it that hold no record at all.
    """
    seen = sorted(set(hour_index(events.event_day, events.event_hour_utc)))
    segments = [[seen[0], seen[0]]]
    for h in seen[1:]:
        if h - segments[-1][1] <= 2:
            segments[-1][1] = h
        else:
            segments.append([h, h])
    first, last = max(segments, key=lambda s: s[1] - s[0])
    return first, last, sorted(set(range(first, last + 1)) - set(seen))


def eligibility(events):
    """One row per player: exclusion status and whether the label window hits an empty hour.

    Install time is only known to the hour, so the 72h window of a player installed
    in hour h may touch hours h+24 .. h+72; both checks use that upper bound.
    """
    first, last, empty = coverage(events)
    p = events.groupby('player_id')[['install_day', 'install_hour_utc']].first()
    installed = hour_index(p.install_day, p.install_hour_utc)
    out = pd.DataFrame(index=p.index)
    out['status'] = 'eligible'
    out.loc[installed + LABEL_END_H + 1 > last + 1, 'status'] = 'censored'
    out.loc[installed < first, 'status'] = 'installed_before_coverage'
    out['gap_in_label_window'] = [
        any(h + OBS_END_H <= e <= h + LABEL_END_H for e in empty) for h in installed]
    return out


def utc_offset_minutes(timezone):
    """'UTC-0530' -> -330. Anything else (e.g. 'OTHER') falls back to UTC."""
    m = re.fullmatch(r'UTC([+-])(\d{2})(\d{2})', str(timezone))
    if not m:
        return 0
    sign = -1 if m[1] == '-' else 1
    return sign * (int(m[2]) * 60 + int(m[3]))


def time_of_day(hour):
    return ('night', 'morning', 'afternoon', 'evening')[hour // 6]


def build_features(events, player_ids):
    """Feature table. Reads observation-window rows only and never the session counters."""
    columns = ['player_id', 'activity_kind', 'sec_since_install', 'install_hour_utc', 'timezone', *STATIC]
    obs = events.loc[(events.sec_since_install < OBS_END_H * HOUR)
                     & events.player_id.isin(player_ids), columns]
    obs = obs.assign(not_install=obs.activity_kind != 'install')
    obs = obs.sort_values(['player_id', 'sec_since_install', 'not_install'], kind='stable')
    first = obs.drop_duplicates('player_id').set_index('player_id')

    X = first[STATIC].copy()
    sessions = obs[obs.activity_kind.isin(SESSION_KINDS)].groupby('player_id').size()
    X['d1_session_count'] = sessions.reindex(X.index, fill_value=0)
    local = [((h * 60 + utc_offset_minutes(tz)) // 60) % 24
             for h, tz in zip(first.install_hour_utc, first.timezone)]
    X['install_hour_local'] = local
    X['time_of_day'] = [time_of_day(h) for h in local]
    return X[FEATURES].sort_index()


def build_labels(events, player_ids):
    back = events[events.activity_kind.isin(SESSION_KINDS)
                  & (events.sec_since_install >= OBS_END_H * HOUR)
                  & (events.sec_since_install < LABEL_END_H * HOUR)]
    ids = pd.Index(sorted(player_ids), name='player_id')
    return pd.Series((~ids.isin(back.player_id)).astype(int), index=ids, name='churn')


def build_table(events):
    """All eligible players (main experiment), with features, label and the empty-hour flag.

    The flag only drives the sensitivity run: empty hours were verified to be zero traffic.
    """
    status = eligibility(events)
    ids = status.index[status.status == 'eligible']
    X = build_features(events, ids)
    table = X.join(build_labels(events, X.index))
    return table.join(status.gap_in_label_window)


def load_events(path=DATA / 'events_anon.csv'):
    return pd.read_csv(path, keep_default_na=False)


def ratio(y):
    return f'n={len(y)}  churn={int(y.sum())}  retained={int(len(y) - y.sum())}  churn_rate={y.mean():.3f}'


def main():
    events = load_events()
    first, last, empty = coverage(events)
    status = eligibility(events)
    table = build_table(events)

    print(f'events: {len(events)}  players: {events.player_id.nunique()}')
    print(f'coverage: day {first // 24} hour {first % 24} -> day {last // 24} hour {last % 24}'
          f'  ({last - first + 1} h, {len(empty)} empty)')
    print('empty hours by UTC hour of day:',
          pd.Series([h % 24 for h in empty]).value_counts().sort_index().to_dict())
    print(f'rows outside coverage: {int((~hour_index(events.event_day, events.event_hour_utc).between(first, last)).sum())}')

    counts = status.status.value_counts()
    gap = table.gap_in_label_window
    print('\nexclusions (players)')
    print(f'  total                      {len(status)}')
    print(f'  installed_before_coverage  {counts.get("installed_before_coverage", 0)}')
    print(f'  censored                   {counts.get("censored", 0)}')
    print(f'  main experiment            {len(table)}')
    print(f'  label window hits an empty hour (kept in main) {int(gap.sum())}')
    print(f'  sensitivity experiment     {int((~gap).sum())}')

    print('\nclass ratio')
    print(f'  main (all eligible)        {ratio(table.churn)}')
    print(f'  sensitivity (no empty hr)  {ratio(table.churn[~gap])}')
    print(f'  empty-hour players only    {ratio(table.churn[gap])}')

    install_day = events.groupby('player_id').install_day.first().reindex(table.index)
    print(f'\ninstall_day range  sensitivity: {install_day[~gap].min()}-{install_day[~gap].max()}'
          f'  empty-hour players: {install_day[gap].min()}-{install_day[gap].max()}')

    ev = events[events.player_id.isin(table.index)]
    d1 = ev[ev.sec_since_install < OBS_END_H * HOUR]
    n_install = d1[d1.activity_kind == 'install'].groupby('player_id').size().reindex(table.index, fill_value=0)
    print('\nconsistency (eligible players)')
    print('  install records in D1 per player:', n_install.value_counts().to_dict())
    # session_count is read here for a data check only; it never enters the features.
    print('  D1 session rows with session_count=1:',
          int(((d1.activity_kind == 'session') & (d1.session_count.astype(str) == '1')).sum()))
    print('  fully identical event rows:', int(ev.duplicated().sum()))
    print('  timezone not parseable (UTC used):',
          int((d1.drop_duplicates('player_id').timezone.map(
              lambda t: not re.fullmatch(r'UTC[+-]\d{4}', str(t)))).sum()))
    print('  d1_session_count quantiles 0/50/90/100:',
          table.d1_session_count.quantile([0, .5, .9, 1]).tolist())
    print(f'\nfeatures ({len(FEATURES)}): {FEATURES}')

    table.to_csv(DATA / 'players.csv')
    print(f'written: v2/data/players.csv (git-ignored)  rows={len(table)}')


if __name__ == '__main__':
    main()
