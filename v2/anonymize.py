"""Anonymise raw hourly attribution exports into a single event table.

Usage (raw data stays outside the repository):
    python v2/anonymize.py --raw "<folder with raw hourly CSVs>" --out v2/data/events_anon.csv

Method (allow-list, not deny-list):
  * Only the columns in KEEP are read; every other column (IP, city, postal code,
    advertising IDs, ISP, user agent, campaign/app names, tokens, ...) is dropped.
  * Device IDs are replaced by random pseudonyms (p0001, ...). The mapping lives only
    in memory and is never written, so pseudonyms cannot be linked back.
  * Absolute timestamps become relative values: day index from the first install day,
    UTC hour of day, and seconds since install.
  * Rare categories (country, language, timezone) seen for fewer than K players are
    merged into "OTHER" (k-anonymity on quasi-identifiers).
Only aggregate counts are printed; no row or ID is ever shown.
"""
import argparse
import collections
import csv
import glob
import os
import secrets

K = 5
ID_COL = '{adid}'
KEEP = {
    '{activity_kind}': 'activity_kind',
    '{created_at}': 'created_at',
    '{installed_at}': 'installed_at',
    '{last_session_time}': 'last_session_time',
    '{session_count}': 'session_count',
    '{lifetime_session_count}': 'lifetime_session_count',
    '{is_organic}': 'is_organic',
    '{country}': 'country',
    '{language}': 'language',
    '{timezone}': 'timezone',
    '{device_type}': 'device_type',
    '{connection_type}': 'connection_type',
    '{att_status}': 'att_status',
    '{tracking_limited}': 'tracking_limited',
}
RARE_COLS = ('country', 'language', 'timezone')
DAY = 86400


def to_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def read_raw(folder):
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, '*.csv'))):
        with open(path, encoding='utf-8', newline='') as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if not header:
                continue
            idx = {col: header.index(col) for col in [ID_COL, *KEEP]}  # first occurrence of duplicated names
            for raw in reader:
                if raw:
                    rows.append({name: raw[idx[col]] for col, name in KEEP.items()} | {'_id': raw[idx[ID_COL]]})
    return rows


def anonymise(rows):
    ids = list(dict.fromkeys(r['_id'] for r in rows))
    secrets.SystemRandom().shuffle(ids)
    pseudo = {real: f'p{i:04d}' for i, real in enumerate(ids, 1)}

    players_per = {c: collections.defaultdict(set) for c in RARE_COLS}
    for r in rows:
        for c in RARE_COLS:
            players_per[c][r[c]].add(r['_id'])
    keep_value = {c: {v for v, p in players_per[c].items() if len(p) >= K and v} for c in RARE_COLS}

    installs = [t for t in (to_int(r['installed_at']) for r in rows) if t]
    day0 = (min(installs) // DAY) * DAY

    out = []
    for r in rows:
        created, installed, last = (to_int(r[k]) for k in ('created_at', 'installed_at', 'last_session_time'))
        rec = {
            'player_id': pseudo[r['_id']],
            'activity_kind': r['activity_kind'],
            'event_day': (created - day0) // DAY if created else '',
            'event_hour_utc': (created % DAY) // 3600 if created else '',
            'install_day': (installed - day0) // DAY if installed else '',
            'install_hour_utc': (installed % DAY) // 3600 if installed else '',
            'sec_since_install': created - installed if created and installed else '',
            'sec_last_session_to_event': created - last if created and last else '',
            'session_count': r['session_count'],
            'lifetime_session_count': r['lifetime_session_count'],
        }
        for c in ('is_organic', 'device_type', 'connection_type', 'att_status', 'tracking_limited'):
            rec[c] = r[c]
        for c in RARE_COLS:
            rec[c] = r[c] if r[c] in keep_value[c] else 'OTHER'
        out.append(rec)
    out.sort(key=lambda x: (x['player_id'], x['event_day'] if x['event_day'] != '' else -1, x['sec_since_install'] or 0))
    return out, keep_value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'data', 'events_anon.csv'))
    args = ap.parse_args()

    rows = read_raw(args.raw)
    out, kept = anonymise(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)

    print(f'rows: {len(out)}  players: {len({r["player_id"] for r in out})}  columns: {len(out[0])}')
    for c in RARE_COLS:
        merged = sum(1 for r in out if r[c] == 'OTHER')
        print(f'{c}: {len(kept[c])} values kept, {merged} rows merged into OTHER (k={K})')
    print(f'written: {args.out}')


if __name__ == '__main__':
    main()
