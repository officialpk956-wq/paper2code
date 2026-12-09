"""Shared object-level task authorization."""


def can_read_task(task, user_id: int, is_admin: bool = False) -> bool:
    return bool(is_admin or task.user_id == user_id)
