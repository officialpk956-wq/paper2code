"""SQL projections and aggregates for Dojo read paths."""

from sqlalchemy import distinct, func, select

from backend.models import DojoSubmission, Problem, User


def global_stats(db):
    active = Problem.is_retired.is_(False)
    row = db.execute(
        select(
            select(func.count(User.id)).scalar_subquery(),
            select(func.count(DojoSubmission.id)).scalar_subquery(),
            select(func.count(Problem.id)).where(active).scalar_subquery(),
            select(func.avg(Problem.acceptance_rate)).where(active).scalar_subquery(),
        )
    ).one()
    return {
        "total_users": row[0],
        "total_submissions": row[1],
        "total_problems": row[2],
        "avg_acceptance_rate": round(float(row[3] or 0), 4),
    }


def user_stats(db, user_id, points):
    solved = (
        select(DojoSubmission.problem_id)
        .where(
            DojoSubmission.user_id == user_id,
            DojoSubmission.is_best.is_(True),
            DojoSubmission.passed.is_(True),
        )
        .distinct()
        .subquery()
    )
    groups = db.execute(
        select(Problem.difficulty, func.count())
        .join(solved, solved.c.problem_id == Problem.id)
        .group_by(Problem.difficulty)
    ).all()
    counts = {}
    for difficulty, count in groups:
        key = difficulty or "Unknown"
        counts[key] = counts.get(key, 0) + count
    total, attempted = db.execute(
        select(
            func.count(DojoSubmission.id), func.count(distinct(DojoSubmission.problem_id))
        ).where(DojoSubmission.user_id == user_id)
    ).one()
    rank = db.scalar(select(func.count(User.id)).where(User.points > (points or 0))) + 1
    return {
        "total_solved": sum(counts.values()),
        "solved_by_difficulty": counts,
        "total_submissions": total,
        "problems_attempted": attempted,
        "leaderboard_rank": rank,
    }
