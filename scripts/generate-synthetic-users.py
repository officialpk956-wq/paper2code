"""Generate exactly 237 labeled test users; never connects to the platform DB."""
import csv
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import create_engine, select, func
from backend.models import User


def main():
    output = ROOT / 'fixtures' / 'synthetic-users'
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(237)
    reference = datetime(2026, 12, 6, 0, 0)
    rows = []
    for number in range(1, 238):
        created = reference - timedelta(days=rng.randint(1, 180))
        points = rng.choice([0, 50, 150, 300, 750, 1500, 3000])
        rows.append({
            'id': number,
            'name': f'Demo User {number:03d}',
            'email': f'synthetic.user{number:03d}@example.test',
            'points': points,
            'weekly_points': rng.randint(0, points // 50) * 50,
            'streak': rng.randint(0, 14) if points else 0,
            'created_at': created.isoformat(),
            'last_active': (reference - timedelta(days=rng.randint(0, min(30, (reference-created).days)))).isoformat(),
            'is_admin': False,
            'is_verified': False,
            'is_email_verified': False,
            'email_drip_opt_out': True,
            'email_digest': False,
            'is_synthetic': True,
        })
    assert len(rows) == len({r['email'] for r in rows}) == 237
    assert all(r['last_active'] >= r['created_at'] for r in rows)
    (output / 'users.json').write_text(json.dumps({
        'dataset_type': 'synthetic_local_test_data', 'count': 237,
        'reference_date': reference.date().isoformat(), 'users': rows,
    }, indent=2) + '\n', encoding='utf-8')
    with (output / 'users.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # A separate SQLite fixture using the real User table. No credentials,
    # verification, administrators, email delivery, or production DB access.
    engine = create_engine('sqlite:///' + (output / 'users.db').as_posix())
    User.__table__.create(engine, checkfirst=True)
    with engine.begin() as connection:
        existing = connection.execute(select(User.__table__.c.email)).scalars().all()
        expected = {row['email'] for row in rows}
        if existing and set(existing) != expected:
            raise RuntimeError('Fixture DB contains unexpected accounts; refusing to change it.')
        if not existing:
            values = []
            for row in rows:
                value = {key: value for key, value in row.items() if key != 'is_synthetic'}
                for key in ('created_at', 'last_active'):
                    value[key] = datetime.fromisoformat(value[key])
                values.append(value)
            connection.execute(User.__table__.insert(), values)
        else:
            for row in rows:
                connection.execute(User.__table__.update().where(
                    User.__table__.c.email == row['email'],
                    User.__table__.c.name == f"Synthetic Test User {row['id']:03d}",
                ).values(name=row['name']))
        assert connection.scalar(select(func.count()).select_from(User.__table__)) == 237
    engine.dispose()
    print(f'Created and verified 237 synthetic users in {output}')


if __name__ == '__main__':
    main()
