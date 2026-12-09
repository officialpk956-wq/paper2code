import json
from pathlib import Path
import pytest
from scripts.verify_infrastructure import RESOURCES, validate

ROOT = Path(__file__).resolve().parents[1]


def inventories():
    desired = json.loads((ROOT / "infra/topology.json").read_text())
    observed = {channel: {**target, **{key: channel + "-" + key for key in RESOURCES},
                          "db_pool": 4, "db_overflow": 2, "db_max": 50, "db_reserve": 10}
                for channel, target in desired.items()}
    return desired, observed


def test_phase29_isolation_and_capacity():
    desired, observed = inventories()
    assert validate(desired, observed) == {"status": "passed", "errors": [],
                                           "db_connection_ceiling": {"staging": 24, "production": 30}}


@pytest.mark.parametrize("resource", RESOURCES)
def test_phase29_shared_resource_rejected(resource):
    desired, observed = inventories()
    observed["staging"][resource] = observed["production"][resource]
    result = validate(desired, observed)
    assert result["status"] == "failed"
    assert resource in str(result)
    assert observed["production"][resource] not in str(result)


def test_phase29_drift_and_capacity():
    desired, observed = inventories()
    observed["production"]["api_replicas"] = 4
    observed["production"]["db_max"] = 20
    result = validate(desired, observed)
    assert result["status"] == "failed"
    assert "production: DB capacity exceeded" in result["errors"]


def test_phase29_cross_bucket_overlap():
    desired, observed = inventories()
    observed["staging"]["backup_bucket"] = observed["production"]["papers_bucket"]
    assert "cross-environment bucket overlap" in validate(desired, observed)["errors"]


def test_phase29_missing_inventory():
    desired, _ = inventories()
    assert validate(desired, {})["status"] == "failed"


def test_phase29_local_compose_isolation():
    import yaml
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    for service in services.values():
        assert all(port.startswith("127.0.0.1:") for port in service.get("ports", []))
    for name in ("api", "worker", "beat"):
        assert services[name]["env_file"] == ["${P2C_DOCKER_ENV_FILE:-.env.docker.example}"]
        env = services[name]["environment"]
        assert env["ENVIRONMENT"] == "development"
        assert all(env[key].startswith("redis://redis:6379/") for key in
                   ("CELERY_BROKER_URL", "CELERY_RESULT_BACKEND", "REDIS_CACHE_URL", "REDIS_SESSIONS_URL", "REDIS_RATE_LIMIT_URL"))
