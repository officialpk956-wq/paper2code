from xml.etree import ElementTree as ET

from backend.services.release_preflight import check
from scripts.verify_backend_acceptance import REQUIRED, verify


def config():
    return {
        "ENVIRONMENT": "production",
        "DATABASE_URL": "postgresql://user:secret@db.example.invalid/p2c?sslmode=verify-full",
        "REDIS_URL": "rediss://user:secret@redis.example.invalid/0",
        "DB_POOL_SIZE": "4", "DB_MAX_OVERFLOW": "2",
        "RELEASE_DB_PROCESSES": "6", "RELEASE_DB_MAX_CONNECTIONS": "50",
        "RELEASE_DB_RESERVED_CONNECTIONS": "10",
        "R2_BUCKET_NAME": "papers", "R2_BACKUP_BUCKET_NAME": "backups",
    }


def test_preflight_pass_and_capacity():
    result = check(config())
    assert result == {"ready": True, "errors": [], "database_connection_ceiling": 36}


def test_preflight_rejects_insecure_and_oversubscribed():
    env = config()
    env.update(DATABASE_URL="postgresql://user:secret@db.example.invalid/p2c?sslmode=disable",
               REDIS_URL="redis://redis.example.invalid", RELEASE_DB_PROCESSES="10",
               DOJO_DISTRIBUTED_ADMISSION="false", R2_BACKUP_BUCKET_NAME="papers")
    result = check(env)
    assert not result["ready"] and len(result["errors"]) == 5
    assert "secret" not in str(result)


def test_invalid_configuration_redacted():
    env = config()
    env["DATABASE_URL"] = "not-a-url-secret"
    result = check(env)
    assert not result["ready"] and "secret" not in str(result)


def test_evidence_gate(tmp_path):
    path = tmp_path / "results.xml"
    root = ET.Element("testsuite")
    for name in REQUIRED:
        ET.SubElement(root, "testcase", name=name)
    ET.ElementTree(root).write(path)
    assert verify(path) == []
    case = root[0]
    ET.SubElement(case, "skipped")
    ET.ElementTree(root).write(path)
    assert case.get("name") in verify(path)
    root.remove(case)
    ET.ElementTree(root).write(path)
    assert case.get("name") in verify(path)


def test_failure_outside_required_suite_blocks(tmp_path):
    path = tmp_path / "results.xml"
    root = ET.Element("testsuite")
    for name in REQUIRED:
        ET.SubElement(root, "testcase", name=name)
    ET.SubElement(ET.SubElement(root, "testcase", name="other"), "failure")
    ET.ElementTree(root).write(path)
    assert verify(path) == ["suite_failure"]
