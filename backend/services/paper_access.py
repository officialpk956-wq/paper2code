"""Paper authorization policy."""

from fastapi import HTTPException


def _assert_paper_readable(p, current_user) -> None:
    """Raise 403 if the paper is private and the caller is not the owner."""
    if p.visibility == "private":
        if not current_user or current_user.id != p.uploaded_by:
            raise HTTPException(status_code=403, detail="Access denied")


def public_paper_by_id(db, paper_id):
    from backend.models import Paper

    return db.query(Paper).filter_by(id=paper_id, visibility="public").first()
