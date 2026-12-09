"""Cross-process operational metrics from durable database state."""

import math
import os
from datetime import UTC, datetime, timedelta, timezone


def snapshot(db, now=None):
    from sqlalchemy import func

    from backend.models import Task, TaskOutbox, UsageLog

    now = now or datetime.now(UTC)
    naive = now.replace(tzinfo=None)
    pending = (
        db.query(TaskOutbox)
        .join(Task, Task.id == TaskOutbox.task_id)
        .filter(Task.status == "pending")
    )
    oldest = pending.with_entities(func.min(TaskOutbox.created_at)).scalar()
    recent = db.query(UsageLog).filter(UsageLog.finished_at >= now - timedelta(hours=24))
    tokens, cost = recent.with_entities(
        func.sum(UsageLog.prompt_tokens + UsageLog.completion_tokens), func.sum(UsageLog.cost_usd)
    ).one()
    return {
        "p2c_pending_tasks": db.query(Task).filter(Task.status == "pending").count(),
        "p2c_running_tasks": db.query(Task).filter(Task.status == "running").count(),
        "p2c_outbox_unpublished": pending.filter(TaskOutbox.published_at.is_(None)).count(),
        "p2c_outbox_oldest_pending_seconds": max(
            0, (naive - oldest.replace(tzinfo=None)).total_seconds()
        )
        if oldest
        else 0,
        "p2c_llm_calls_24h": recent.count(),
        "p2c_llm_non_success_24h": recent.filter(UsageLog.outcome != "success").count(),
        "p2c_llm_accounted_tokens_24h": int(tokens or 0),
        "p2c_llm_recorded_cost_usd_24h": float(cost or 0),
    }


def resource_limits(env=None):
    env = os.environ if env is None else env
    result = {}
    for key, metric in [
        ("P2C_API_MEMORY_LIMIT_BYTES", "p2c_api_memory_limit_bytes"),
        ("P2C_API_CPU_LIMIT_CORES", "p2c_api_cpu_limit_cores"),
    ]:
        try:
            value = float(env.get(key, ""))
        except (ValueError, TypeError):
            continue
        if math.isfinite(value) and value > 0:
            result[metric] = value
    return result


def exposition():
    from prometheus_client import CollectorRegistry, Gauge, generate_latest

    from backend.database import SessionLocal

    registry = CollectorRegistry()
    for name, value in resource_limits().items():
        Gauge(name, name.replace("_", " "), registry=registry).set(value)
    available = Gauge(
        "p2c_durable_metrics_available", "Durable metrics snapshot succeeded", registry=registry
    )
    try:
        with SessionLocal() as db:
            values = snapshot(db)
        for name, value in values.items():
            Gauge(name, name.replace("_", " "), registry=registry).set(value)
        available.set(1)
    except Exception:
        available.set(0)
    return generate_latest(registry)
