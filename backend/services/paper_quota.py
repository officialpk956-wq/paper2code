"""Shared quota policy, parameterized for callers and regression tests."""

import datetime

from fastapi import HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.models import Task


def check_paper_quota(db: Session, user_id: int, monthly_limit: int) -> None:
    """Raise 429 if the user has exceeded their monthly paper upload quota."""
    if monthly_limit <= 0:
        return
    month_start = datetime.datetime.utcnow().replace(
        day=1, hour=0, minute=0, second=0, microsecond=0
    )
    count = (
        db.query(func.count(Task.id))
        .filter(
            Task.user_id == user_id,
            Task.type == "paper.codegen",
            Task.created_at >= month_start,
        )
        .scalar()
        or 0
    )
    if count >= monthly_limit:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Monthly paper limit reached ({monthly_limit} papers/month). "
                "Upgrade your plan for unlimited uploads."
            ),
        )


def check_storage_quota(
    db: Session, user_id: int, storage_limit_bytes: int, additional_bytes: int = 0
) -> None:
    """Raise 429 if user would exceed their storage quota."""
    if storage_limit_bytes <= 0:
        return
    from backend.models import User

    user = db.query(User).filter_by(id=user_id).first()
    if not user:
        return
    used = (user.storage_bytes_used or 0) + additional_bytes
    if used > storage_limit_bytes:
        limit_mb = storage_limit_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=429,
            detail=f"Storage quota exceeded ({limit_mb} MB limit). Delete papers to free space.",
        )
