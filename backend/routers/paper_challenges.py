from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import Paper, PaperChallenge, PaperChallengePart, PaperPartSubmission, User
from backend.modules.auth.dependencies import get_current_user
from backend.modules.security.http_limiter import limiter
from backend.services.e2b_service import run_code_in_sandbox
from backend.services.progress_service import award_xp
from backend.services.sandbox_admission import SandboxBusy, admission

router = APIRouter(prefix="/api/papers", tags=["Paper Challenges"])


class RunCodeRequest(BaseModel):
    code: str = Field(min_length=1, max_length=10000)


def _require_paper_access(db: Session, paper_id: int, user: User) -> Paper:
    paper = db.query(Paper).filter(Paper.id == paper_id).first()
    if not paper or (
        paper.visibility != "public" and paper.uploaded_by != user.id and not user.is_admin
    ):
        raise HTTPException(status_code=404, detail="Paper not found")
    return paper


def _require_part(db: Session, paper_id: int, challenge_id: int, part_id: int, user: User):
    _require_paper_access(db, paper_id, user)
    part = (
        db.query(PaperChallengePart)
        .join(PaperChallenge, PaperChallengePart.challenge_id == PaperChallenge.id)
        .filter(
            PaperChallengePart.id == part_id,
            PaperChallenge.id == challenge_id,
            PaperChallenge.paper_id == paper_id,
            PaperChallenge.is_published == True,
        )
        .first()
    )
    if not part:
        raise HTTPException(status_code=404, detail="Part not found")
    return part


@router.get("/{paper_id}/challenges")
def get_paper_challenges(
    paper_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    _require_paper_access(db, paper_id, current_user)

    challenges = (
        db.query(PaperChallenge)
        .filter(PaperChallenge.paper_id == paper_id, PaperChallenge.is_published == True)
        .order_by(PaperChallenge.order_idx)
        .all()
    )

    # Prefetch all passed submissions for this user & paper's challenges
    part_ids = [p.id for c in challenges for p in c.parts]
    passed_subs = (
        db.query(PaperPartSubmission.part_id)
        .filter(
            PaperPartSubmission.user_id == current_user.id,
            PaperPartSubmission.part_id.in_(part_ids),
            PaperPartSubmission.passed == True,
        )
        .all()
    )
    passed_part_ids = {s[0] for s in passed_subs}

    result = []
    for challenge in challenges:
        parts_res = []
        for part in challenge.parts:
            user_passed = part.id in passed_part_ids
            is_locked = False
            if part.unlock_requires_part_id and part.unlock_requires_part_id not in passed_part_ids:
                is_locked = True

            parts_res.append(
                {
                    "id": part.id,
                    "challenge_id": part.challenge_id,
                    "order_idx": part.order_idx,
                    "title": part.title,
                    "description_md": part.description_md,
                    "paper_section_md": part.paper_section_md,
                    "setup_code": None if is_locked else part.setup_code,
                    "starter_code": "" if is_locked else part.starter_code,
                    "unlock_requires_part_id": part.unlock_requires_part_id,
                    "xp_reward": part.xp_reward,
                    "created_at": part.created_at,
                    "user_passed": user_passed,
                    "is_locked": is_locked,
                }
            )

        result.append(
            {
                "id": challenge.id,
                "title": challenge.title,
                "description": challenge.description,
                "order_idx": challenge.order_idx,
                "parts": parts_res,
            }
        )

    return result


@router.get("/{paper_id}/challenges/{challenge_id}/parts/{part_id}")
def get_challenge_part(
    paper_id: int,
    challenge_id: int,
    part_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    part = _require_part(db, paper_id, challenge_id, part_id, current_user)

    if part.unlock_requires_part_id:
        has_passed = (
            db.query(PaperPartSubmission)
            .filter(
                PaperPartSubmission.user_id == current_user.id,
                PaperPartSubmission.part_id == part.unlock_requires_part_id,
                PaperPartSubmission.passed == True,
            )
            .first()
        )
        if not has_passed:
            raise HTTPException(status_code=403, detail="Complete the previous part first")

    return {
        "id": part.id,
        "challenge_id": part.challenge_id,
        "order_idx": part.order_idx,
        "title": part.title,
        "description_md": part.description_md,
        "paper_section_md": part.paper_section_md,
        "setup_code": part.setup_code,
        "starter_code": part.starter_code,
        "unlock_requires_part_id": part.unlock_requires_part_id,
        "xp_reward": part.xp_reward,
    }


@router.post("/{paper_id}/challenges/{challenge_id}/parts/{part_id}/executions")
# deprecated alias
@router.post("/{paper_id}/challenges/{challenge_id}/parts/{part_id}/run", deprecated=True)
@limiter.limit("60/hour")
def run_challenge_part(
    request: Request,
    paper_id: int,
    challenge_id: int,
    part_id: int,
    payload: RunCodeRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    part = _require_part(db, paper_id, challenge_id, part_id, current_user)

    if part.unlock_requires_part_id:
        has_passed = (
            db.query(PaperPartSubmission)
            .filter(
                PaperPartSubmission.user_id == current_user.id,
                PaperPartSubmission.part_id == part.unlock_requires_part_id,
                PaperPartSubmission.passed == True,
            )
            .first()
        )
        if not has_passed:
            raise HTTPException(status_code=403, detail="Complete the previous part first")

    if not payload.code.strip() or len(payload.code.encode("utf-8")) > 10000:
        raise HTTPException(status_code=400, detail="Provide non-empty code up to 10KB")
    setup, tests, reward = part.setup_code or "", part.test_code, part.xp_reward
    user_id = current_user.id
    db.rollback()
    try:
        with admission.slot():
            res = run_code_in_sandbox(user_code=payload.code, setup_code=setup, test_code=tests)
    except SandboxBusy as exc:
        raise HTTPException(
            status_code=503, detail=str(exc), headers={"Retry-After": "2"}
        ) from None
    if res.get("exit_code") == -1 and res.get("time_ms", 0) == 0:
        raise HTTPException(status_code=503, detail="Execution service unavailable; retry shortly")
    passed = res.get("passed", False)
    # Serialize first-pass rewards per user on PostgreSQL, after releasing sandbox capacity.
    db.query(User).filter(User.id == user_id).with_for_update().one()
    part = _require_part(db, paper_id, challenge_id, part_id, current_user)

    # Check if they already solved it BEFORE adding new submission
    prior_pass = None
    if passed:
        prior_pass = (
            db.query(PaperPartSubmission)
            .filter(
                PaperPartSubmission.user_id == current_user.id,
                PaperPartSubmission.part_id == part.id,
                PaperPartSubmission.passed == True,
            )
            .first()
        )

    submission = PaperPartSubmission(
        user_id=current_user.id,
        part_id=part.id,
        code=payload.code,
        passed=passed,
        stdout=res.get("stdout"),
        stderr=res.get("stderr"),
        time_ms=res.get("time_ms"),
    )
    db.add(submission)

    xp_earned = 0
    if passed and not prior_pass:
        submission.is_best = True
        db.flush()
        xp_earned = reward
        award_xp(
            db,
            current_user.id,
            "paper.part.solved",
            f"paper_part-{part.id}",
            amount_override=xp_earned,
            commit=False,
        )

    db.commit()

    return {
        "passed": passed,
        "stdout": res.get("stdout"),
        "stderr": res.get("stderr"),
        "time_ms": res.get("time_ms"),
        "xp_earned": xp_earned,
    }


@router.get("/{paper_id}/challenges/{challenge_id}/parts/{part_id}/progress")
def get_part_progress(
    paper_id: int,
    challenge_id: int,
    part_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _require_part(db, paper_id, challenge_id, part_id, current_user)
    subs = (
        db.query(PaperPartSubmission)
        .filter(
            PaperPartSubmission.user_id == current_user.id, PaperPartSubmission.part_id == part_id
        )
        .order_by(PaperPartSubmission.created_at.desc())
        .all()
    )

    passed = any(s.passed for s in subs)
    best_sub = next((s.id for s in subs if s.is_best), None)

    attempts = [{"id": s.id, "passed": s.passed, "created_at": s.created_at} for s in subs]

    return {
        "attempts": len(subs),
        "passed": passed,
        "best_submission_id": best_sub,
        "history": attempts,
    }
