from fastapi import APIRouter, HTTPException

from backend.database import ping_db

router = APIRouter(tags=["Health"])

from fastapi import Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.database import get_db


def _dependency_health(db: Session):
    checks = {}
    overall = "healthy"

    # Check DB
    try:
        db.execute(text("SELECT 1"))
        checks["database"] = "healthy"
    except Exception as e:
        checks["database"] = "unhealthy"
        overall = "unhealthy"

    # Check Redis
    try:
        from backend.redis_config import session_redis

        if session_redis is None:
            raise Exception("Redis connection is None")
        session_redis.ping()
        checks["redis"] = "healthy"
    except Exception as e:
        checks["redis"] = "unhealthy"
        if overall != "unhealthy":
            overall = "degraded"

    return overall, checks


@router.get("/health")
@router.get("/api/health")
def health_check(db: Session = Depends(get_db)):
    overall, checks = _dependency_health(db)
    status_code = 200 if overall in ["healthy", "degraded"] else 503
    return JSONResponse({"status": overall, "checks": checks}, status_code=status_code)


@router.get("/api/health/live")
def health_live():
    return {"status": "alive"}


@router.get("/api/health/release")
def health_release():
    import os
    import re

    channel = os.getenv("P2C_RELEASE_CHANNEL", "").strip()
    revision = os.getenv("P2C_RELEASE_SHA", "").strip()
    if channel not in {"staging", "production"} or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise HTTPException(status_code=503, detail="Release identity unavailable")
    return JSONResponse(
        {"channel": channel, "revision": revision}, headers={"Cache-Control": "no-store"}
    )


@router.get("/api/health/ready")
def health_ready(db: Session = Depends(get_db)):
    overall, _ = _dependency_health(db)
    ready = overall == "healthy"
    return JSONResponse({"ready": ready}, status_code=200 if ready else 503)


@router.get("/api/health/db")
def health_db():
    status = {"ok": ping_db()["ok"]}
    if not status["ok"]:
        raise HTTPException(status_code=503, detail=status)
    return status


@router.get("/api/health/redis")
def health_redis():
    from backend.redis_config import session_redis

    try:
        if session_redis is None:
            raise Exception("Redis connection is None")
        session_redis.ping()
        return {"status": "ok", "redis": "connected"}
    except Exception as e:
        raise HTTPException(status_code=503, detail="Service unavailable")


@router.get("/api/health/celery")
def health_celery():
    from backend.celery_app import celery_app

    broker_reachable = False
    worker_responding = False
    try:
        with celery_app.connection_for_read(connect_timeout=1) as connection:
            connection.ensure_connection(max_retries=0)
            broker_reachable = True
            replies = celery_app.control.ping(timeout=1, connection=connection)
            worker_responding = any(
                reply.get("ok") == "pong" for worker in replies for reply in worker.values()
            )
    except Exception:
        # Connection errors may contain credential-bearing URLs; keep them private.
        pass
    ready = broker_reachable and worker_responding
    return JSONResponse(
        {
            "ready": ready,
            "broker_reachable": broker_reachable,
            "worker_responding": worker_responding,
        },
        status_code=200 if ready else 503,
    )


from backend import metrics
from backend.dependencies import get_current_user
from backend.models import User


def get_current_admin(current_user: User = Depends(get_current_user)) -> User:
    if not current_user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    return current_user


@router.get("/api/health/e2b")
async def health_e2b(current_user: User = Depends(get_current_admin)):
    from fastapi.concurrency import run_in_threadpool

    from backend.services.e2b_service import run_code_in_sandbox

    try:
        res = await run_in_threadpool(
            run_code_in_sandbox, user_code='print("ok")', run_timeout_ms=5000
        )
        if res.get("passed"):
            return {"status": "ok", "e2b": "connected"}
        else:
            raise Exception(res.get("stderr") or "Trivial run failed")
    except Exception as e:
        raise HTTPException(status_code=503, detail="Service unavailable")


@router.get("/api/health/celery/details")
def health_celery_details(current_user: User = Depends(get_current_admin)):
    from backend.celery_app import celery_app

    return {
        "broker_configured": bool(celery_app.conf.broker_url),
        "result_backend_configured": bool(celery_app.conf.result_backend),
        "broker_tls": bool(celery_app.conf.broker_use_ssl),
        "result_backend_tls": bool(celery_app.conf.redis_backend_use_ssl),
    }


@router.get("/api/metrics")
def get_metrics(current_user: User = Depends(get_current_admin)):
    return metrics.get_metrics()


@router.get("/api/health/outbox")
def health_outbox(db: Session = Depends(get_db), current_user: User = Depends(get_current_admin)):
    from backend.services.task_outbox import outbox_health

    return outbox_health(db)


@router.get("/api/health/backup")
def health_backup(current_user: User = Depends(get_current_admin)):
    import os

    from backend.services.database_backup import backup_freshness
    from backend.services.storage_service import _R2_BUCKET_NAME, _r2_client

    bucket = os.getenv("R2_BACKUP_BUCKET_NAME", "")
    if not bucket or bucket == _R2_BUCKET_NAME:
        return JSONResponse({"ok": False, "reason": "not_configured"}, status_code=503)
    try:
        result = backup_freshness(_r2_client(), bucket)
    except Exception:
        result = {"ok": False, "reason": "storage_unavailable"}
    return JSONResponse(result, status_code=200 if result["ok"] else 503)
