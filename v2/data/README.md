# Data (not in the repository)

`events_anon.csv` is produced locally by `v2/anonymize.py` from the raw hourly attribution
exports and is git-ignored. Neither the raw nor the anonymised data is published.

Columns: `player_id` (random pseudonym), `activity_kind`, `event_day`, `event_hour_utc`,
`install_day`, `install_hour_utc`, `sec_since_install`, `sec_last_session_to_event`,
`session_count`, `lifetime_session_count`, `is_organic`, `device_type`, `connection_type`,
`att_status`, `tracking_limited`, `country`, `language`, `timezone`.

Dates are relative (day 0 = first install day); categories seen for fewer than 5 players are `OTHER`.
