"""Transactional grading persistence shared by API and worker."""

RUN_TIMEOUT_MS = 10_000


def _mark_best_submission(db, user_id: int, problem_id: str, submission_id: int, time_ms) -> None:
    """Mark `submission_id` as is_best=True when it improves the user's best time."""
    from backend.models import DojoSubmission

    prev_best = (
        db.query(DojoSubmission)
        .filter_by(user_id=user_id, problem_id=problem_id, is_best=True)
        .first()
    )
    is_better = prev_best is None or (
        time_ms is not None and (prev_best.time_ms is None or time_ms < prev_best.time_ms)
    )
    if is_better:
        if prev_best:
            prev_best.is_best = False
        sub = db.query(DojoSubmission).filter_by(id=submission_id).first()
        if sub:
            sub.is_best = True
    db.flush()


def _update_acceptance_rate(db, problem_id: str) -> None:
    """Recalculate and persist Problem.acceptance_rate after each submission."""
    from sqlalchemy import func

    from backend.models import DojoSubmission, Problem

    total = (
        db.query(func.count(func.distinct(DojoSubmission.user_id)))
        .filter_by(problem_id=problem_id)
        .scalar()
    ) or 0
    passed = (
        db.query(func.count(func.distinct(DojoSubmission.user_id)))
        .filter_by(problem_id=problem_id, passed=True)
        .scalar()
    ) or 0
    rate = round(passed / total, 4) if total > 0 else 0.0
    problem = db.query(Problem).filter_by(id=problem_id).first()
    if problem:
        problem.acceptance_rate = rate
        db.flush()


def _grade_and_record(db, user_id: int, problem, code: str, *, commit=True, grader=None) -> dict:
    """
    Grade `code` against `problem.test_cases` (v2 structured cases or legacy
    harness), persist a DojoSubmission with the per-case breakdown, update
    activity / XP / streak / is_best / acceptance rate / achievements, and
    return the grading result dict.

    Shared by the synchronous route and the Celery task so grading logic lives
    in exactly one place.
    """
    from sqlalchemy import update

    from backend.models import DojoSubmission, Problem, User

    if grader is None:
        from backend.services.dojo_grading import grade as grader
    from backend.services.progress_service import award_xp, update_user_activity

    cpu_ms = problem.time_limit_ms or RUN_TIMEOUT_MS
    mem_mb = problem.memory_limit_mb or 256
    problem_id = problem.id
    version = problem.version or 1
    test_cases = problem.test_cases
    # The caller owns a clean read-only session up to this point. Never hold a
    # pooled connection across slow external execution or discard pending writes.
    if db.new or db.dirty or db.deleted:
        raise RuntimeError("Grading requires a clean session")
    db.rollback()
    result = grader(test_cases, code, cpu_time_ms=cpu_ms, memory_mb=mem_mb)
    # Serialize short persistence transactions per account and problem, not sandbox work.
    if db.execute(update(User).where(User.id == user_id).values(points=User.points)).rowcount != 1:
        raise RuntimeError("Grading account unavailable")
    if (
        db.execute(
            update(Problem)
            .where(
                Problem.id == problem_id, Problem.version == version, Problem.is_retired.is_(False)
            )
            .values(version=Problem.version)
        ).rowcount
        != 1
    ):
        raise RuntimeError("Problem changed during grading")
    db.get(User, user_id, populate_existing=True)
    db.refresh(problem)

    submission = DojoSubmission(
        user_id=user_id,
        problem_id=problem.id,
        code=code,
        passed=result.get("passed", False),
        stdout=result.get("stdout"),
        stderr=result.get("stderr"),
        time_ms=result.get("time_ms"),
        problem_version=problem.version or 1,
        cases_json=result.get("cases"),
        num_passed=result.get("num_passed"),
        num_total=result.get("total"),
    )
    db.add(submission)
    db.flush()

    update_user_activity(db, user_id, commit=False)
    if submission.passed:
        _mark_best_submission(db, user_id, problem.id, submission.id, submission.time_ms)
        difficulty = problem.difficulty.lower() if problem.difficulty else "easy"
        event = f"dojo.solved.{difficulty}"
        award_xp(db, user_id, event, entity_id=problem.id, commit=False)
        from backend.services.achievement_service import check_and_award

        check_and_award(db, user_id, event, {"problem_id": problem.id}, commit=False)
    else:
        award_xp(db, user_id, "dojo.attempt", entity_id=problem.id, commit=False)

    _update_acceptance_rate(db, problem.id)
    result["submission_id"] = submission.id
    if commit:
        db.commit()
    return result


def grade_and_record(db, user_id, problem, code, *, commit=True, grader=None):
    try:
        return _grade_and_record(db, user_id, problem, code, commit=commit, grader=grader)
    except Exception:
        db.rollback()
        raise
