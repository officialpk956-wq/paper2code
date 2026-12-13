"""Fail release CI when mandatory live integration evidence is missing or skipped."""
import sys
from pathlib import Path
from xml.etree import ElementTree

REQUIRED = {
    "test_phase22_session_journey",
    "test_phase23_private_learning_isolation",
    "test_phase26_correlation",
    "test_phase30_lock_integrity",
    "test_phase30_safe_template",
    "test_phase29_isolation_and_capacity",
    "test_phase29_drift_and_capacity",
    "test_phase29_local_compose_isolation",
    "test_phase28_healthy_release",
    "test_phase27_db_transaction_failure",
    "test_phase27_broker_and_worker_failure",
    "test_phase27_redis_failure_closed",
    "test_phase27_provider_timeout_and_recovery",
    "test_phase26_metrics_auth",
    "test_phase26_durable_snapshot",
    "test_phase25_concurrent_http[postgres]",
    "test_phase25_outbox_backlog[postgres]",
    "test_phase24_staging_rejects_wrong_release",
    "test_phase24_staging_verified_paper",
    "test_phase24_release_identity",
    "test_phase22_postgres_journeys[postgres]",
    "test_phase22_learning_and_tutor_journey",
    "test_phase22_pdf_source_and_codegen",
    "test_phase22_upload_recovery_journey",
    "test_phase22_paper_and_dojo_journey",
    "test_postgres_migrated_concurrent_claim",
    "test_postgres_concurrent_paper_challenge_rewards",
    "test_postgres_fenced_claim",
    "test_postgres_duplicate_requests_and_worker_claims",
    "test_postgres_stress_pool_release",
    "test_real_redis_when_configured",
    "test_http_task_recovery_and_authorization",
    "test_readiness_failure_and_recovery",
    "test_postgres_retention_skip_locked",
    "test_postgres_history_index_plan",
    "test_real_redis_stats_cache",
}


def verify(path):
    root = ElementTree.parse(path).getroot()
    cases = list(root.iter("testcase"))
    failures = []
    for name in sorted(REQUIRED):
        matching = [case for case in cases if case.get("name") == name]
        if len(matching) != 1 or any(
            child.tag in {"failure", "error", "skipped"} for case in matching for child in case
        ):
            failures.append(name)
    if not cases or any(child.tag in {"failure", "error"} for case in cases for child in case):
        failures.append("suite_failure")
    return failures


if __name__ == "__main__":
    try:
        missing = verify(Path(sys.argv[1]))
    except (IndexError, OSError, ElementTree.ParseError):
        sys.exit("Acceptance evidence missing or invalid")
    if missing:
        sys.exit("Required checks not passed: " + ", ".join(missing))
    print("Mandatory acceptance evidence passed")
