"""
backend/services/achievement_service.py

Achievement catalogue + event-triggered award logic.

Usage:
    from backend.services.achievement_service import check_and_award, seed_achievements
    check_and_award(db, user_id, "paper.uploaded")
    check_and_award(db, user_id, "dojo.solved.hard", {"problem_id": "..."})
"""

import logging

from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.models import Achievement, DojoSubmission, Task, User, UserAchievement

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Catalogue — seeded on startup (idempotent)
# ---------------------------------------------------------------------------

ACHIEVEMENTS = [
    {
        "slug": "first-paper",
        "title": "First Upload",
        "description": "Upload your first research paper.",
        "icon": "📄",
        "xp_reward": 50,
        "category": "Learning",
    },
    {
        "slug": "paper-master",
        "title": "Paper Master",
        "description": "Upload 10 research papers.",
        "icon": "📚",
        "xp_reward": 200,
        "category": "Learning",
    },
    {
        "slug": "first-solve",
        "title": "First Blood",
        "description": "Solve your first Dojo problem.",
        "icon": "⚔️",
        "xp_reward": 50,
        "category": "Learning",
    },
    {
        "slug": "easy-streak-3",
        "title": "Warm Up",
        "description": "Solve 3 Easy problems.",
        "icon": "🔥",
        "xp_reward": 100,
        "category": "Learning",
    },
    {
        "slug": "hard-conqueror",
        "title": "Hard Conqueror",
        "description": "Solve a Hard difficulty problem.",
        "icon": "🏔️",
        "xp_reward": 300,
        "category": "Learning",
    },
    {
        "slug": "week-streak-7",
        "title": "Week Warrior",
        "description": "Maintain a 7-day activity streak.",
        "icon": "📅",
        "xp_reward": 200,
        "category": "Consistency",
    },
    {
        "slug": "month-streak-30",
        "title": "Unstoppable",
        "description": "Maintain a 30-day activity streak.",
        "icon": "🌟",
        "xp_reward": 1000,
        "category": "Consistency",
    },
    {
        "slug": "ai-curious",
        "title": "AI Curious",
        "description": "Ask the AI Tutor 10 questions.",
        "icon": "🤖",
        "xp_reward": 100,
        "category": "Learning",
    },
    {
        "slug": "leaderboard-top-10",
        "title": "Top 10",
        "description": "Reach the top 10 on the all-time leaderboard.",
        "icon": "🏆",
        "xp_reward": 300,
        "category": "Community",
    },
    {
        "slug": "early-adopter",
        "title": "Early Adopter",
        "description": "One of the first 100 users to join Paper2Code.",
        "icon": "🌱",
        "xp_reward": 500,
        "category": "Community",
    },
]


def seed_achievements(db: Session) -> int:
    """Insert missing achievements (idempotent). Returns count of new rows."""
    added = 0
    for spec in ACHIEVEMENTS:
        exists = db.query(Achievement).filter_by(slug=spec["slug"]).first()
        if not exists:
            db.add(Achievement(**spec))
            added += 1
    if added:
        db.commit()
    return added


# ---------------------------------------------------------------------------
# Award logic
# ---------------------------------------------------------------------------


def _award(
    db: Session, user_id: int, slug: str, payload: dict | None = None, *, commit=True
) -> bool:
    """Use a savepoint so duplicate achievements never roll back the caller."""
    from backend.models import Notification
    from backend.services.progress_service import award_xp

    ach = db.query(Achievement).filter_by(slug=slug).first()
    if not ach:
        return False
    # Lock account before inserting its achievement, matching grading.
    if db.execute(update(User).where(User.id == user_id).values(points=User.points)).rowcount != 1:
        return False
    try:
        with db.begin_nested():
            db.add(UserAchievement(user_id=user_id, achievement_id=ach.id, payload=payload))
            db.flush()
    except IntegrityError:
        return False
    award_xp(
        db,
        user_id,
        "achievement.earned",
        entity_id=slug,
        amount_override=ach.xp_reward,
        commit=False,
    )
    db.add(
        Notification(
            user_id=user_id,
            type="achievement.unlocked",
            title=f"Achievement unlocked: {ach.title}",
            body=ach.description,
            payload={"slug": slug, "xp_reward": ach.xp_reward, "icon": ach.icon},
        )
    )
    if commit:
        db.commit()
    return True


def check_and_award(
    db: Session, user_id: int, event: str, context: dict | None = None, *, commit=True
) -> list[str]:
    """
    Check all achievements that can be triggered by `event`.
    Returns list of newly-awarded slugs.
    """

    def award(db, user_id, slug, payload=None):
        return _award(db, user_id, slug, payload, commit=commit)

    awarded = []

    if event == "paper.uploaded":
        if award(db, user_id, "first-paper"):
            awarded.append("first-paper")
        paper_count = (
            db.query(Task)
            .filter(
                Task.user_id == user_id,
                Task.type == "paper.codegen",
                Task.status == "completed",
            )
            .count()
        )
        if paper_count >= 10 and award(db, user_id, "paper-master"):
            awarded.append("paper-master")

    elif event in ("dojo.solved.easy", "dojo.solved.medium", "dojo.solved.hard"):
        if award(db, user_id, "first-solve", context):
            awarded.append("first-solve")

        if event == "dojo.solved.hard" and award(db, user_id, "hard-conqueror", context):
            awarded.append("hard-conqueror")

        easy_solves = (
            db.query(DojoSubmission)
            .filter(
                DojoSubmission.user_id == user_id,
                DojoSubmission.passed == True,
            )
            .join(DojoSubmission.problem)
            .filter_by(difficulty="Easy")
            .count()
        )
        if easy_solves >= 3 and award(db, user_id, "easy-streak-3"):
            awarded.append("easy-streak-3")

    elif event == "streak.updated":
        streak = (context or {}).get("streak", 0)
        if streak >= 7 and award(db, user_id, "week-streak-7"):
            awarded.append("week-streak-7")
        if streak >= 30 and award(db, user_id, "month-streak-30"):
            awarded.append("month-streak-30")

    elif event == "tutor.query":
        tutor_count = (context or {}).get("queries_today", 0)
        if tutor_count >= 10 and award(db, user_id, "ai-curious"):
            awarded.append("ai-curious")

    elif event == "user.registered":
        total_users = db.query(User).count()
        if total_users <= 100 and award(db, user_id, "early-adopter"):
            awarded.append("early-adopter")

    elif event == "leaderboard.top10":
        if award(db, user_id, "leaderboard-top-10", context):
            awarded.append("leaderboard-top-10")

    return awarded
