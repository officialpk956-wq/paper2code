"""Offline comparison of approved and observed infrastructure inventories (no credentials)."""
import argparse
import json
from pathlib import Path

RESOURCES = ("postgres_instance", "redis_instance", "vector_instance", "papers_bucket",
             "backup_bucket", "signing_key_id", "provider_project", "alert_destination")
NUMBERS = ("api_replicas", "worker_replicas", "worker_concurrency", "beat_replicas",
           "api_memory_mib", "worker_memory_mib", "beat_memory_mib", "api_cpu_cores")


def validate(desired, observed):
    errors = []
    ceilings = {}
    for channel in ("staging", "production"):
        target = desired.get(channel, {})
        actual = observed.get(channel, {})
        for key in ("app", *NUMBERS):
            if key not in target or actual.get(key) != target[key]:
                errors.append(f"{channel}: drift or missing {key}")
        for key in NUMBERS:
            if type(target.get(key)) is not int or target[key] < 1:
                errors.append(f"{channel}: invalid {key}")
        if target.get("beat_replicas") != 1:
            errors.append(f"{channel}: exactly one scheduler required")
        if channel == "production" and (type(target.get("api_replicas")) is not int or target["api_replicas"] < 2):
            errors.append("production: at least two API replicas required")
        for key in RESOURCES:
            if not isinstance(actual.get(key), str) or not actual[key].strip():
                errors.append(f"{channel}: missing {key}")
        if actual.get("papers_bucket") == actual.get("backup_bucket"):
            errors.append(f"{channel}: backup bucket must be separate")
        try:
            values = [actual[k] for k in ("db_pool", "db_overflow", "db_max", "db_reserve")]
            if any(type(v) is not int for v in values):
                raise ValueError
            pool, overflow, maximum, reserve = values
            if pool < 1 or overflow < 0 or not 0 < reserve < maximum:
                raise ValueError
            # Worker parent plus prefork children; beat and API processes.
            processes = actual["api_replicas"] + actual["beat_replicas"] + actual["worker_replicas"] * (1 + actual["worker_concurrency"])
            ceiling = processes * (pool + overflow)
            ceilings[channel] = ceiling
            if ceiling > maximum - reserve:
                errors.append(f"{channel}: DB capacity exceeded")
        except (KeyError, TypeError, ValueError):
            errors.append(f"{channel}: invalid DB capacity inputs")
    a, b = observed.get("staging", {}), observed.get("production", {})
    for key in ("app", *RESOURCES):
        if a.get(key) and a.get(key) == b.get(key):
            errors.append(f"shared staging/production resource: {key}")
    if ({a.get("papers_bucket"), a.get("backup_bucket")} & {b.get("papers_bucket"), b.get("backup_bucket")}) - {None, ""}:
        errors.append("cross-environment bucket overlap")
    return {"status": "passed" if not errors else "failed", "errors": errors, "db_connection_ceiling": ceilings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed", type=Path, required=True)
    parser.add_argument("--desired", type=Path, default=Path("infra/topology.json"))
    args = parser.parse_args()
    try:
        result = validate(json.loads(args.desired.read_text(encoding="utf-8-sig")),
                          json.loads(args.observed.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, TypeError, AttributeError):
        result = {"status": "failed", "errors": ["Invalid or missing inventory"]}
    print(json.dumps(result, indent=2))
    return int(result["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
