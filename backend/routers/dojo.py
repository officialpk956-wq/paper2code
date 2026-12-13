import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from slowapi.util import get_remote_address
from sqlalchemy import func, or_
from sqlalchemy.orm import Session, load_only

from backend.database import get_db
from backend.dependencies import get_current_user
from backend.models import DojoSubmission, Problem, User
from backend.modules.security.http_limiter import limiter
from backend.services.dojo_grading import public_test_view
from core.dojo import get_exercise_list, get_public_exercise, get_solution

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Dojo"])


@router.get("/problems")
def get_problems(
    difficulty: str | None = Query(None, description="Filter by difficulty: Easy, Medium, Hard"),
    category: str | None = Query(None, description="Filter by category (partial match)"),
    q: str | None = Query(None, min_length=2, max_length=200, description="Full-text search"),
    db: Session = Depends(get_db),
):
    """List active problems with optional filtering."""
    query = db.query(Problem).filter(Problem.is_retired == False)
    if difficulty:
        query = query.filter(Problem.difficulty.ilike(difficulty))
    if category:
        query = query.filter(Problem.category.ilike(f"%{category}%"))
    if q:
        pat = f"%{q}%"
        query = query.filter(
            or_(
                Problem.title.ilike(pat),
                Problem.description.ilike(pat),
                Problem.category.ilike(pat),
            )
        )
    problems = (
        query.options(
            load_only(
                Problem.id,
                Problem.slug,
                Problem.title,
                Problem.difficulty,
                Problem.category,
                Problem.estimated_time,
                Problem.tags,
                Problem.is_retired,
                Problem.version,
                Problem.time_limit_ms,
                Problem.acceptance_rate,
                raiseload=True,
            )
        )
        .order_by(Problem.id)
        .all()
    )
    return [
        {
            "id": p.id,
            "slug": p.slug,
            "title": p.title,
            "difficulty": p.difficulty,
            "category": p.category,
            "estimated_time": p.estimated_time,
            "tags": p.tags,
            "is_retired": p.is_retired,
            "version": p.version,
            "time_limit_ms": p.time_limit_ms,
            "acceptance_rate": float(p.acceptance_rate) if p.acceptance_rate is not None else None,
        }
        for p in problems
    ]


@router.get("/problems/{problem_id}")
def get_problem(problem_id: str, db: Session = Depends(get_db)):
    prob = db.query(Problem).filter_by(id=problem_id).first()
    if not prob:
        raise HTTPException(status_code=404, detail="Problem not found")
    return {
        "id": prob.id,
        "slug": prob.slug,
        "title": prob.title,
        "difficulty": prob.difficulty,
        "category": prob.category,
        "description": prob.description,
        "estimated_time": prob.estimated_time,
        "tags": prob.tags,
        "related_architectures": prob.related_architectures,
        "related_papers": prob.related_papers,
        "related_math": prob.related_math,
        "learning_points": prob.learning_points,
        "visualization_url": prob.visualization_url,
        "python_template": prob.python_template,
        # Hidden test cases + expected values + harness/forward_ref are NEVER
        # sent to the client — only the sample cases + statement/think-prompts.
        "tests": public_test_view(prob.test_cases),
        "hints": prob.hints,
        "explanation": prob.explanation,
        "is_retired": prob.is_retired,
        "version": prob.version,
        "time_limit_ms": prob.time_limit_ms,
        "acceptance_rate": float(prob.acceptance_rate)
        if prob.acceptance_rate is not None
        else None,
    }


TOPIC_ARCH = {
    "attention": ("transformer", "Transformer"),
    "convolution": ("resnet", "ResNet"),
    "normalization": ("vit", "ViT"),
    "embedding": ("bert", "BERT"),
    "residual": ("resnet", "ResNet"),
    "transformer": ("transformer", "Transformer"),
}

TOPIC_DOMAIN = {
    "numpy": ("/learn/mathematics", "Mathematics"),
    "array": ("/learn/mathematics", "Mathematics"),
    "gradient": ("/learn/deep-learning", "Deep Learning"),
    "attention": ("/learn/natural-language-processing", "Natural Language Processing"),
    "convolution": ("/learn/computer-vision", "Computer Vision"),
    "embedding": ("/learn/natural-language-processing", "Natural Language Processing"),
    "normalization": ("/learn/deep-learning", "Deep Learning"),
}


@router.get("/dojo/problems/{slug}/related")
def get_problem_related(
    slug: str,
    db: Session = Depends(get_db),
):
    # The path segment may be the problem id OR its slug — match either. Existing
    # rows can carry a stale/empty slug (the seeder was insert-only for slug), and
    # the frontend calls this with the id, so a slug-only lookup 404s in prod.
    prob = db.query(Problem).filter(or_(Problem.slug == slug, Problem.id == slug)).first()
    if not prob:
        raise HTTPException(status_code=404, detail="Problem not found")

    arch_slug = None
    arch_name = None
    learn_path = "/learn/deep-learning"
    learn_name = "Deep Learning"

    topics = getattr(prob, "topics", getattr(prob, "tags", [])) or []

    for t in topics:
        if t in TOPIC_ARCH and arch_slug is None:
            arch_slug, arch_name = TOPIC_ARCH[t]
        if t in TOPIC_DOMAIN and learn_path == "/learn/deep-learning":
            learn_path, learn_name = TOPIC_DOMAIN[t]

    paper_id = None
    paper_title = None

    query = (prob.title or "") + " " + " ".join(topics)
    try:
        from backend.services.paper_access import public_paper_by_id
        from backend.services.vector_service import semantic_search

        results = semantic_search(query, limit=1)
        if results:
            paper_id_val = results[0] if isinstance(results[0], int) else results[0].get("id")
            paper = public_paper_by_id(db, paper_id_val)
            if paper:
                paper_id = paper.id
                paper_title = paper.title
    except Exception:
        pass

    return {
        "arch_slug": arch_slug,
        "arch_name": arch_name,
        "paper_id": paper_id,
        "paper_title": paper_title,
        "learn_path": learn_path,
        "learn_name": learn_name,
    }


@router.get("/dojo/exercises")
def dojo_list_exercises():
    return {"exercises": get_exercise_list()}


@router.get("/dojo/exercises/{exercise_id}")
def dojo_get_exercise(exercise_id: str):
    ex = get_public_exercise(exercise_id)
    if not ex:
        raise HTTPException(status_code=404, detail=f"Exercise '{exercise_id}' not found")
    return ex


@router.get("/dojo/exercises/{exercise_id}/solution")
def dojo_get_solution(
    exercise_id: str, current_user=Depends(get_current_user), db: Session = Depends(get_db)
):
    from backend.models import DojoSubmission

    passed = (
        db.query(DojoSubmission)
        .filter(
            DojoSubmission.user_id == current_user.id,
            DojoSubmission.problem_id == exercise_id,
            DojoSubmission.passed == True,
        )
        .first()
    )

    if not passed and not getattr(current_user, "is_admin", False):
        raise HTTPException(status_code=403, detail="Solve the problem before viewing the solution")

    sol = get_solution(exercise_id)
    if not sol:
        raise HTTPException(status_code=404, detail=f"Exercise '{exercise_id}' not found")
    return sol


# NOTE: the old POST /dojo/submissions + /dojo/submit_exercise endpoints were
# removed — they trusted a client-sent `passed` flag (no code to grade), letting
# a user self-award XP/achievements. All real grading now goes through the
# server-graded POST /dojo/code-submissions. (audit item #6)


@router.get("/problems/{problem_id}/submissions")
def problem_submission_history(
    problem_id: str,
    limit: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return the current user's submission history for a problem, newest first."""
    prob = db.query(Problem).filter_by(id=problem_id).first()
    if not prob:
        raise HTTPException(status_code=404, detail="Problem not found")

    total = (
        db.query(func.count(DojoSubmission.id))
        .filter_by(user_id=current_user.id, problem_id=problem_id)
        .scalar()
        or 0
    )
    rows = (
        db.query(DojoSubmission)
        .filter_by(user_id=current_user.id, problem_id=problem_id)
        .with_entities(
            DojoSubmission.id,
            DojoSubmission.passed,
            DojoSubmission.time_ms,
            DojoSubmission.created_at,
            func.substr(DojoSubmission.stdout, 1, 500).label("stdout"),
            func.substr(DojoSubmission.stderr, 1, 300).label("stderr"),
        )
        .order_by(DojoSubmission.created_at.desc(), DojoSubmission.id.desc())
        .limit(limit)
        .all()
    )
    return {
        "problem_id": problem_id,
        "total": total,
        "submissions": [
            {
                "id": s.id,
                "passed": s.passed,
                "time_ms": s.time_ms,
                "created_at": s.created_at.isoformat() if s.created_at else None,
                "stdout": (s.stdout or "")[:500],
                "stderr": (s.stderr or "")[:300],
            }
            for s in rows
        ],
    }


@router.get("/problems/{problem_id}/stats")
def problem_stats(problem_id: str, db: Session = Depends(get_db)):
    """
    Return acceptance rate and submission totals for a problem.
    Acceptance rate = distinct users who passed / distinct users who attempted.
    """
    prob = db.query(Problem).filter_by(id=problem_id).first()
    if not prob:
        raise HTTPException(status_code=404, detail="Problem not found")

    total_users = (
        db.query(func.count(func.distinct(DojoSubmission.user_id)))
        .filter_by(problem_id=problem_id)
        .scalar()
    ) or 0

    passed_users = (
        db.query(func.count(func.distinct(DojoSubmission.user_id)))
        .filter_by(problem_id=problem_id, passed=True)
        .scalar()
    ) or 0

    total_submissions = (
        db.query(func.count(DojoSubmission.id)).filter_by(problem_id=problem_id).scalar()
    ) or 0

    acceptance_rate = round(passed_users / total_users, 4) if total_users > 0 else 0.0

    return {
        "problem_id": problem_id,
        "total_users": total_users,
        "passed_users": passed_users,
        "total_submissions": total_submissions,
        "acceptance_rate": acceptance_rate,
    }


@router.get("/dojo/submissions")
def user_submission_history(
    problem_id: str | None = Query(None, description="Filter to a specific problem"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return the current user's submission history (all problems unless problem_id given), newest first."""
    query = db.query(DojoSubmission).filter_by(user_id=current_user.id)
    if problem_id:
        query = query.filter(DojoSubmission.problem_id == problem_id)
    total = query.count()
    rows = (
        query.with_entities(
            DojoSubmission.id,
            DojoSubmission.problem_id,
            DojoSubmission.passed,
            DojoSubmission.is_best,
            DojoSubmission.time_ms,
            DojoSubmission.problem_version,
            DojoSubmission.created_at,
            func.substr(DojoSubmission.stdout, 1, 500).label("stdout"),
            func.substr(DojoSubmission.stderr, 1, 300).label("stderr"),
        )
        .order_by(DojoSubmission.created_at.desc(), DojoSubmission.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "submissions": [
            {
                "id": s.id,
                "problem_id": s.problem_id,
                "passed": s.passed,
                "is_best": s.is_best,
                "time_ms": s.time_ms,
                "problem_version": s.problem_version,
                "created_at": s.created_at.isoformat() if s.created_at else None,
                "stdout": (s.stdout or "")[:500],
                "stderr": (s.stderr or "")[:300],
            }
            for s in rows
        ],
    }


def _dojo_user_key(request: Request) -> str:
    """Per-user rate limit key for dojo code submission — falls back to IP."""
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer "):
        try:
            import jwt as _jwt

            from backend.modules.security.jwt_rotation import resolve_signing_secret

            token = auth[7:]
            payload = _jwt.decode(
                token,
                resolve_signing_secret(token),
                algorithms=["HS256"],
                options={"verify_aud": False, "verify_iss": False, "verify_exp": False},
            )
            uid = payload.get("user_id")
            if uid is not None:
                return f"dojo:{uid}"
        except Exception:
            pass
    return get_remote_address(request)


class DojoCodeSubmitRequest(BaseModel):
    problem_id: str = Field(..., max_length=256)
    code: str = Field(..., max_length=65536)
    stdin: str | None = Field(default=None, max_length=65536)


@router.post("/dojo/code-submissions")
# deprecated alias
@router.post("/dojo/submit", deprecated=True)
@limiter.limit("30/hour", key_func=_dojo_user_key)
def submit_dojo_code(
    req: DojoCodeSubmitRequest,
    request: Request,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    import os

    prob = db.query(Problem).filter_by(id=req.problem_id, is_retired=False).first()
    if not prob:
        raise HTTPException(status_code=404, detail="Problem not found")

    if len(req.code.encode("utf-8")) > 10000:
        raise HTTPException(status_code=400, detail="Code exceeds maximum size of 10KB")

    from backend.services.dojo_jobs import SubmissionConflict, enqueue, execute, response
    from backend.services.task_outbox import mark_published, publish_dojo

    key = request.headers.get("Idempotency-Key")
    if key is not None and (not key.strip() or len(key) > 128):
        raise HTTPException(status_code=400, detail="Invalid Idempotency-Key")
    sync = (os.getenv("DOJO_SYNC_GRADING") or "true").lower() != "false"
    from backend.services.sandbox_admission import SandboxBusy, admission

    try:
        if sync and key is None:
            from backend.services.dojo_recording import grade_and_record

            with admission.slot():
                return {
                    **grade_and_record(db, current_user.id, prob, req.code),
                    "status": "completed",
                }
        try:
            task, created = enqueue(db, current_user.id, prob, req.code, req.stdin or "", key)
        except SubmissionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        task_id = task.id
        if task.status == "pending":
            if sync:
                with admission.slot():
                    execute(db, task_id, req.code)
            elif created:
                try:
                    publish_dojo(task_id, [req.code])
                    mark_published(db, task_id)
                except Exception:
                    db.rollback()  # durable outbox retries publication
    except SandboxBusy as exc:
        raise HTTPException(
            status_code=503, detail=str(exc), headers={"Retry-After": "2"}
        ) from None
    db.expire_all()
    from backend.models import Task

    return response(db.get(Task, task_id))


# ---------------------------------------------------------------------------
# POST /api/dojo/runs — synchronous, UNGRADED execution ("Run" button)
# Executes the code as-is in the Piston sandbox and returns the result
# directly. No DojoSubmission row, no XP, no streak — unlike code-submissions
# this is a scratchpad run, and being synchronous it works without a Celery
# worker deployed.
# ---------------------------------------------------------------------------


class DojoRunRequest(BaseModel):
    problem_id: str = Field(..., max_length=256)
    code: str = Field(..., max_length=65536)
    stdin: str | None = Field(default=None, max_length=65536)


@router.post("/dojo/runs")
@limiter.limit("60/hour", key_func=_dojo_user_key)
async def run_dojo_code(
    req: DojoRunRequest,
    request: Request,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    from backend.services.dojo_execution_service import RUN_TIMEOUT_MS, execute_python

    prob = db.query(Problem).filter_by(id=req.problem_id, is_retired=False).first()
    if not prob:
        raise HTTPException(status_code=404, detail="Problem not found")

    if len(req.code.encode("utf-8")) > 10000:
        raise HTTPException(status_code=400, detail="Code exceeds maximum size of 10KB")

    timeout_ms = prob.time_limit_ms or RUN_TIMEOUT_MS
    db.rollback()  # release the read connection before sandbox execution
    from backend.services.sandbox_admission import SandboxBusy, admission

    try:
        async with admission.async_slot():
            return await execute_python(req.code, req.stdin or "", run_timeout_ms=timeout_ms)
    except SandboxBusy as exc:
        raise HTTPException(
            status_code=503, detail=str(exc), headers={"Retry-After": "2"}
        ) from None


@router.post("/dojo/sample-runs")
@limiter.limit("60/hour", key_func=_dojo_user_key)
async def run_dojo_samples(
    req: DojoRunRequest,
    request: Request,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Evaluate public cases without recording a submission or granting XP."""
    from fastapi.concurrency import run_in_threadpool

    from backend.services.dojo_grading import grade
    from backend.services.sandbox_admission import SandboxBusy, admission

    prob = db.query(Problem).filter_by(id=req.problem_id, is_retired=False).first()
    if not prob:
        raise HTTPException(status_code=404, detail="Problem not found")
    if len(req.code.encode("utf-8")) > 10000:
        raise HTTPException(status_code=400, detail="Code exceeds maximum size of 10KB")
    spec = prob.test_cases
    if not isinstance(spec, dict):
        raise HTTPException(status_code=400, detail="Public sample evaluation is unavailable")
    samples = [case for case in spec.get("cases", []) if case.get("kind") == "sample"]
    if not samples:
        raise HTTPException(status_code=400, detail="No public sample tests configured")
    public_spec = {**spec, "cases": samples}
    timeout = prob.time_limit_ms or 10000
    memory = prob.memory_limit_mb or 256
    db.rollback()
    try:
        async with admission.async_slot():
            return await run_in_threadpool(
                grade, public_spec, req.code, cpu_time_ms=timeout, memory_mb=memory
            )
    except SandboxBusy as exc:
        raise HTTPException(
            status_code=503, detail=str(exc), headers={"Retry-After": "2"}
        ) from None


class ExecuteRequest(BaseModel):
    code: str = Field(..., max_length=65536)
    stdin: str = Field(default="", max_length=4096)


@router.post("/dojo/execute")
@limiter.limit("30/minute", key_func=_dojo_user_key)
async def execute_code(
    body: ExecuteRequest,
    request: Request,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    from backend.services.dojo_execution_service import RUN_TIMEOUT_MS, execute_python

    if len(body.code.encode("utf-8")) > 65536:
        raise HTTPException(status_code=400, detail="Code too large")

    from backend.services.sandbox_admission import SandboxBusy, admission

    db.rollback()
    try:
        async with admission.async_slot():
            return await execute_python(body.code, body.stdin, run_timeout_ms=RUN_TIMEOUT_MS)
    except SandboxBusy as exc:
        raise HTTPException(
            status_code=503, detail=str(exc), headers={"Retry-After": "2"}
        ) from None


# ---------------------------------------------------------------------------
# POST /api/submissions/{id}/share  — mark best submission as public (P1)
# ---------------------------------------------------------------------------


@router.post("/submissions/{submission_id}/share")
def share_submission(
    submission_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    sub = db.query(DojoSubmission).filter_by(id=submission_id).first()
    if not sub:
        raise HTTPException(status_code=404, detail="Submission not found")
    if sub.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not your submission")
    if not sub.is_best:
        raise HTTPException(status_code=400, detail="Only best submissions can be shared")
    sub.is_public = True
    db.commit()
    return {"submission_id": submission_id, "is_public": True}


# ---------------------------------------------------------------------------
# GET /api/problems/{id}/solutions  — top-N public best submissions (P1)
# ---------------------------------------------------------------------------


@router.get("/problems/{problem_id}/solutions")
def problem_solutions(
    problem_id: str,
    limit: int = Query(10, ge=1, le=50),
    db: Session = Depends(get_db),
):
    prob = db.query(Problem).filter_by(id=problem_id).first()
    if not prob:
        raise HTTPException(status_code=404, detail="Problem not found")
    rows = (
        db.query(DojoSubmission)
        .filter_by(problem_id=problem_id, is_best=True, is_public=True)
        .order_by(DojoSubmission.time_ms.asc())
        .limit(limit)
        .all()
    )
    return {
        "problem_id": problem_id,
        "total": len(rows),
        "solutions": [
            {
                "id": s.id,
                "user_id": s.user_id,
                "time_ms": s.time_ms,
                "code": s.code,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            }
            for s in rows
        ],
    }


# ---------------------------------------------------------------------------
# GET /api/dojo/global-stats  — global aggregate stats (P2)
# ---------------------------------------------------------------------------


@router.get("/dojo/global-stats")
@router.get("/dojo/stats")
def dojo_global_stats(db: Session = Depends(get_db)):
    from backend.redis_config import cache_redis
    from backend.repositories.dojo_stats_repository import global_stats
    from backend.services.dojo_stats_cache import public_stats

    return public_stats(cache_redis, lambda: global_stats(db))


# ---------------------------------------------------------------------------
# GET /api/me/dojo-stats  — per-user summary (P2)
# ---------------------------------------------------------------------------


@router.get("/me/dojo-stats")
def my_dojo_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    from backend.repositories.dojo_stats_repository import user_stats

    return {
        "user_id": current_user.id,
        "streak": current_user.streak,
        "points": current_user.points,
        **user_stats(db, current_user.id, current_user.points),
    }


# ---------------------------------------------------------------------------
# POST /api/submissions/{id}/review  — trigger an AI code review
# ---------------------------------------------------------------------------


@router.post("/submissions/{submission_id}/review")
@limiter.limit("10/hour", key_func=_dojo_user_key)
def trigger_submission_review(
    submission_id: int,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    sub = db.query(DojoSubmission).filter_by(id=submission_id).first()
    if not sub:
        raise HTTPException(status_code=404, detail="Submission not found")
    if sub.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not your submission")

    if sub.review_text:
        return {"status": "ready", "submission_id": submission_id}

    from backend.tasks.review_tasks import review_submission_task

    review_submission_task.delay(submission_id)

    return {"status": "pending", "submission_id": submission_id}


# ---------------------------------------------------------------------------
# GET /api/submissions/{id}/review  — get the AI code review text
# ---------------------------------------------------------------------------


@router.get("/submissions/{submission_id}/review")
def get_submission_review(
    submission_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    sub = db.query(DojoSubmission).filter_by(id=submission_id).first()
    if not sub:
        raise HTTPException(status_code=404, detail="Submission not found")
    if sub.user_id != current_user.id and not sub.is_public:
        raise HTTPException(status_code=403, detail="Not your submission")

    if not sub.review_text:
        return {"status": "pending", "review_text": None}

    return {"status": "ready", "review_text": sub.review_text}
