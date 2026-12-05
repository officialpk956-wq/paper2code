"""Import labeled fixtures into an explicitly selected existing local SQLite app DB."""
import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine, select, func

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.models import User


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', required=True, type=Path)
    args = parser.parse_args()
    target = args.database.resolve(strict=True)
    if not target.is_relative_to(ROOT) or target.suffix != '.db':
        parser.error('Select an existing .db file inside this local workspace.')
    data = json.loads((ROOT / 'fixtures/synthetic-users/users.json').read_text(encoding='utf-8'))
    rows = data['users']
    assert data['dataset_type'] == 'synthetic_local_test_data'
    assert len(rows) == len({row['email'] for row in rows}) == 237
    assert all(row['is_synthetic'] and row['name'].startswith('Demo User ')
               and row['email'].endswith('@example.test') for row in rows)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup = target.with_name(f'{target.stem}.before-synthetic-{stamp}.db')
    with sqlite3.connect(target) as source, sqlite3.connect(backup) as destination:
        source.backup(destination)
    engine = create_engine('sqlite:///' + target.as_posix())
    table = User.__table__
    expected = {row['email'] for row in rows}
    inserted = 0
    with engine.begin() as connection:
        before = connection.scalar(select(func.count()).select_from(table))
        existing = dict(connection.execute(select(table.c.email, table.c.name)
                                          .where(table.c.email.in_(expected))).all())
        for row in rows:
            if row['email'] in existing:
                old_name = f"Synthetic Test User {row['id']:03d}"
                if existing[row['email']] == old_name:
                    connection.execute(table.update().where(
                        table.c.email == row['email'], table.c.name == old_name,
                    ).values(name=row['name']))
                    continue
                if existing[row['email']] != row['name']:
                    raise RuntimeError('An existing non-fixture account uses a fixture email; import stopped.')
                continue
            value = {key: value for key, value in row.items()
                     if key not in ('id', 'is_synthetic')}
            for key in ('created_at', 'last_active'):
                value[key] = datetime.fromisoformat(value[key])
            connection.execute(table.insert().values(**value))
            inserted += 1
        count = connection.scalar(select(func.count()).select_from(table).where(table.c.email.in_(expected)))
        after = connection.scalar(select(func.count()).select_from(table))
        assert count == 237 and after == before + inserted
    engine.dispose()
    print(f'Imported {inserted}; synthetic users: {count}; total app users: {after}.')
    print(f'Database: {target}\nBackup: {backup}')


if __name__ == '__main__':
    main()
