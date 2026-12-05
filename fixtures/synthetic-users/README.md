# Synthetic users for local testing

Exactly 237 fictional users, generated with a fixed seed and reference date of December 6, 2026. These are not registered customers or evidence of platform adoption.

- `users.csv`: spreadsheet-friendly export, with an explicit `is_synthetic` column.
- `users.json`: structured export with dataset classification and count.
- `users.db`: isolated SQLite fixture containing the platform's actual `users` table schema.

Generate again from the repository root with `.venv\Scripts\python.exe scripts/generate-synthetic-users.py`.

Every account is named Demo User, uses the reserved `example.test` domain, is unverified, has no password and no administrator access. Email notifications are disabled. The fixture supports list, profile, and ranking tests; these accounts cannot sign in. Dates, points, and streaks are invented test values.

The generator never reads or writes the configured application database. It refuses to modify the fixture database if unexpected accounts exist. Production accounts and public user counts are untouched.

To add these records to an existing local app SQLite database, use `.venv\Scripts\python.exe scripts/import-synthetic-users.py --database .user-walkthrough.db`. The importer creates a SQLite backup first, preserves existing IDs/accounts, and skips already-imported synthetic emails. It accepts only existing workspace-local `.db` files. These test accounts remain labeled and cannot sign in.

Imported into the running local walkthrough app database: 237 synthetic users plus the existing walkthrough account (238 total). The real leaderboard API returns the synthetic records; its normal positive-points filter and 200-row limit mean it does not list every record at once.
