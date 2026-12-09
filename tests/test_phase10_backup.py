from unittest.mock import Mock, patch

import pytest

from backend.services.database_backup import digest, dump_database, pg_environment, upload_backup


def test_credentials_and_tls():
    env = pg_environment("postgresql+psycopg2://user:p%40ss@host/db?sslmode=verify-full")
    assert env["PGPASSWORD"] == "p@ss"
    assert env["PGSSLMODE"] == "verify-full"
    with pytest.raises(ValueError, match="TLS required"):
        pg_environment("postgresql://user:pass@host/db?sslmode=disable")


def test_checked_archive(tmp_path):
    path = tmp_path / "backup.dump"
    path.write_bytes(b"fake archive")
    with patch("subprocess.run", return_value=Mock(returncode=0)) as run:
        metadata = dump_database("postgresql://user:pass@host/db", path)
    assert metadata == {"size_bytes": 12, "sha256": digest(path)}
    assert run.call_count == 2
    assert "pass" not in run.call_args_list[0].args[0]


def test_failed_dump(tmp_path):
    with patch("subprocess.run", return_value=Mock(returncode=1)):
        with pytest.raises(RuntimeError, match="dump failed"):
            dump_database("postgresql://user:pass@host/db", tmp_path / "backup.dump")


def test_private_upload_metadata(tmp_path):
    path = tmp_path / "archive.dump"
    path.write_bytes(b"archive")
    metadata = {"size_bytes": 7, "sha256": digest(path)}
    client = Mock()
    client.head_object.return_value = {
        "ContentLength": 7,
        "Metadata": {"sha256": metadata["sha256"]},
    }
    upload_backup(client, "private", "database-backups/test.dump", path, metadata)
    client.upload_file.assert_called_once()
    with pytest.raises(ValueError, match="Private backup destination"):
        upload_backup(client, "private", "papers/test.dump", path, metadata)
    client.head_object.return_value["ContentLength"] = 8
    with pytest.raises(RuntimeError, match="mismatch"):
        upload_backup(client, "private", "database-backups/test.dump", path, metadata)


def test_verified_download_and_corruption(tmp_path):
    import hashlib

    from backend.services.database_backup import download_verified_backup

    client = Mock()
    data = b"archive"
    client.head_object.return_value = {
        "ContentLength": len(data),
        "Metadata": {"sha256": hashlib.sha256(data).hexdigest()},
    }
    client.download_file.side_effect = lambda bucket, key, path: (
        __import__("pathlib").Path(path).write_bytes(data)
    )
    target = tmp_path / "verified.dump"
    with patch("subprocess.run", return_value=Mock(returncode=0)):
        assert download_verified_backup(client, "private", "database-backups/test.dump", target)[
            "size_bytes"
        ] == len(data)
    assert target.read_bytes() == data
    with pytest.raises(ValueError, match="new destination"):
        download_verified_backup(client, "private", "database-backups/test.dump", target)
    client.head_object.return_value["Metadata"]["sha256"] = "0" * 64
    bad = tmp_path / "bad.dump"
    with pytest.raises(RuntimeError, match="integrity mismatch"):
        download_verified_backup(client, "private", "database-backups/test.dump", bad)
    assert not bad.exists()


def test_backup_freshness():
    from datetime import UTC, datetime, timedelta

    from backend.services.database_backup import backup_freshness

    now = datetime(2026, 12, 8, 12, tzinfo=UTC)
    client = Mock()
    pages = client.get_paginator.return_value.paginate
    pages.return_value = [
        {
            "Contents": [
                {
                    "Key": "database-backups/test.dump",
                    "Size": 5,
                    "LastModified": now - timedelta(hours=24),
                }
            ]
        }
    ]
    client.head_object.return_value = {"ContentLength": 5, "Metadata": {"sha256": "a" * 64}}
    assert backup_freshness(client, "private", now=now) == {
        "ok": True,
        "age_hours": 24.0,
        "reason": "fresh",
    }
    client.head_object.return_value["Metadata"] = {}
    assert not backup_freshness(client, "private", now=now)["ok"]
    pages.return_value = [
        {
            "Contents": [
                {
                    "Key": "database-backups/test.dump",
                    "Size": 5,
                    "LastModified": now - timedelta(hours=31),
                }
            ]
        }
    ]
    assert backup_freshness(client, "private", now=now)["reason"] == "no_recent_backup"
