"""Durable admission control using the existing usage ledger."""

import datetime
import json
import os

from sqlalchemy import func, update

from backend.database import SessionLocal
from backend.models import UsageLog, User
from core.llm_client import BudgetExceededError
from core.llm_transport import TRANSIENT_ERRORS, ProviderUnavailableError


def _used(db, user_id, now):
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return (
        db.query(func.sum(UsageLog.prompt_tokens + UsageLog.completion_tokens))
        .filter(
            UsageLog.user_id == user_id,
            UsageLog.created_at >= start,
            UsageLog.created_at < start + datetime.timedelta(days=1),
        )
        .scalar()
        or 0
    )


def daily_usage(user_id: int) -> int:
    with SessionLocal() as db:
        user = db.get(User, user_id)
        return (
            -1
            if user and user.is_admin
            else _used(db, user_id, datetime.datetime.now(datetime.UTC))
        )


def estimate_prompt(options):
    # Conservative UTF-8 byte estimate plus protocol overhead. Not a provider tokenizer.
    payload = {
        k: options[k] for k in ("messages", "tools", "response_format", "functions") if k in options
    }
    return len(json.dumps(payload, default=str, ensure_ascii=False).encode("utf-8")) + 256


def reserve_usage(db, user_id, action, options, *, budget, now=None, max_inflight=4):
    now = now or datetime.datetime.now(datetime.UTC)
    prompt = estimate_prompt(options)
    completion = int(options["max_tokens"])
    if user_id is not None:
        # A no-op write obtains an account row lock on PostgreSQL and serializes SQLite writers.
        if (
            db.execute(update(User).where(User.id == user_id).values(points=User.points)).rowcount
            != 1
        ):
            raise BudgetExceededError("AI account unavailable")
        user = db.get(User, user_id)
        if not user.is_admin and _used(db, user_id, now) + prompt + completion > budget:
            db.rollback()
            raise BudgetExceededError("Daily LLM token budget exceeded. Try again tomorrow.")
        if (
            db.query(UsageLog)
            .filter(UsageLog.user_id == user_id, UsageLog.lease_until > now)
            .count()
            >= max_inflight
        ):
            db.rollback()
            raise BudgetExceededError("Too many concurrent AI requests. Try again shortly.")
    model = options.get("model")
    recent = (
        db.query(UsageLog.outcome)
        .filter(
            UsageLog.requested_model == model,
            UsageLog.finished_at >= now - datetime.timedelta(seconds=60),
            UsageLog.outcome.in_(("success", "provider_failure")),
        )
        .order_by(UsageLog.finished_at.desc(), UsageLog.id.desc())
        .limit(3)
        .all()
    )
    if len(recent) == 3 and all(row[0] == "provider_failure" for row in recent):
        db.rollback()
        raise ProviderUnavailableError("AI provider temporarily unavailable. Try again shortly.")
    row = UsageLog(
        user_id=user_id,
        action=action,
        prompt_tokens=prompt,
        completion_tokens=completion,
        model=model,
        requested_model=model,
        outcome="reserved",
        lease_until=now
        + datetime.timedelta(seconds=max(300, float(options.get("timeout", 60)) * 3)),
        created_at=now,
    )
    db.add(row)
    db.flush()
    reservation = row.id
    db.commit()
    return reservation


def settle_usage(db, reservation, record):
    prompt, completion = record["prompt_tokens"], record["completion_tokens"]
    error = record.get("error_type")
    transient = error in TRANSIENT_ERRORS
    outcome = (
        "provider_failure"
        if transient
        else ("unknown" if error or prompt is None or completion is None else "success")
    )
    values = {
        "outcome": outcome,
        "finished_at": datetime.datetime.now(datetime.UTC),
        "lease_until": None,
    }
    if prompt is not None and completion is not None:
        values.update(
            prompt_tokens=max(0, prompt),
            completion_tokens=max(0, completion),
            model=record["served_model"] or record["requested_model"],
            cost_usd=record.get("cost_usd") or 0,
        )
    db.execute(
        update(UsageLog)
        .where(UsageLog.id == reservation, UsageLog.outcome == "reserved")
        .values(**values)
    )
    db.commit()


def usage_callbacks(user_id: int | None, action: str):
    def reserve(options):
        with SessionLocal() as db:
            return reserve_usage(
                db,
                user_id,
                action,
                options,
                budget=int(os.getenv("LLM_DAILY_TOKEN_BUDGET_PER_USER", "100000")),
                max_inflight=max(1, int(os.getenv("LLM_MAX_INFLIGHT_PER_USER", "4"))),
            )

    def settle(reservation, record):
        with SessionLocal() as db:
            settle_usage(db, reservation, record)

    return reserve, settle
