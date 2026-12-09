"""Stable task polling response contract."""

from typing import Any

from pydantic import BaseModel


class TaskStatusResponse(BaseModel):
    id: str
    status: str
    type: str
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: str | None = None
