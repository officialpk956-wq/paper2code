import datetime
import json
import logging
import os
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.config import PaperSettings
from backend.database import get_db
from backend.dependencies import get_current_user, get_optional_user
from backend.models import Paper, Task
from backend.services.paper_access import _assert_paper_readable as _assert_paper_readable
from backend.services.paper_graph_response import _build_response as _build_response
from backend.services.paper_presentation import (
    _module_to_dict as _module_to_dict,
)
from backend.services.paper_presentation import (
    get_paper_info as get_paper_info,
)
from backend.services.paper_presentation import (
    safe_dict as safe_dict,
)
from backend.services.paper_presentation import (
    safe_list as safe_list,
)
from backend.services.paper_quota import check_paper_quota, check_storage_quota
from backend.services.paper_upload import _read_limited as _read_limited

logger = logging.getLogger(__name__)

_paper_settings = PaperSettings.from_env()
_PAPER_MONTHLY_LIMIT = _paper_settings.monthly_limit
_STORAGE_QUOTA_BYTES = _paper_settings.storage_limit_bytes


def _check_paper_quota(db: Session, user_id: int) -> None:
    check_paper_quota(db, user_id, _PAPER_MONTHLY_LIMIT)


def _check_storage_quota(db: Session, user_id: int, additional_bytes: int = 0) -> None:
    check_storage_quota(db, user_id, _STORAGE_QUOTA_BYTES, additional_bytes)


router = APIRouter(prefix="/api", tags=["Papers"])


class TextRequest(BaseModel):
    text: str = Field(..., max_length=50000)


class CompareRequest(BaseModel):
    text_a: str = Field(..., max_length=50000)
    text_b: str = Field(..., max_length=50000)


class GraphRequest(BaseModel):
    name: str = Field(default="Architect Session", max_length=500)
    layers: list[dict[str, Any]]


# deprecated alias, remove after frontend migration


# deprecated alias, remove after frontend migration


# deprecated alias, remove after frontend migration


@router.get("/papers")
def list_papers(
    q: str | None = Query(None, min_length=2, max_length=200, description="Search title/abstract"),
    domain: str | None = Query(None, description="Filter by architecture type / domain tag"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user=Depends(get_optional_user),
):

    from backend.repositories.paper_repository import catalogue_page

    paper_ids = []
    if q:
        from backend.services.vector_service import semantic_search

        paper_ids = semantic_search(q, limit=20)
    papers, has_more = catalogue_page(
        db,
        user_id=current_user.id if current_user else None,
        q=q,
        domain=domain,
        skip=skip,
        limit=limit,
        ranked_ids=paper_ids,
    )
    results = []

    categories = {}
    largest_model = {"name": None, "params": 0}
    most_complex_model = {"name": None, "flops": 0}
    total_modules = 0

    for p, modules_count in papers:
        title, arch_type, status, support_level = get_paper_info(p)
        flops_analysis = p.flops_analysis or {}

        params = flops_analysis.get("total_params_estimate", 0)
        flops = flops_analysis.get("total_flops_score", 0)

        if status != "Draft":
            total_modules += modules_count
            categories[arch_type] = categories.get(arch_type, 0) + 1
            if params > largest_model["params"]:
                largest_model = {"name": title, "params": params}
            if flops > most_complex_model["flops"]:
                most_complex_model = {"name": title, "flops": flops}

        results.append(
            {
                "id": p.id,
                "title": title,
                "authors": p.authors,
                "abstract": p.abstract,
                "visibility": p.visibility,
                "uploaded_by": p.uploaded_by,
                "created_at": p.created_at.isoformat() if p.created_at else None,
                "architecture_type": arch_type,
                "module_count": modules_count,
                "parameter_count": params,
                "flops": flops,
                "status": status,
                "support_level": support_level,
            }
        )

    res = {
        "summary": {
            "total_papers": sum(1 for p in results if p["status"] != "Draft"),
            "total_modules": total_modules,
            "architecture_categories": categories,
            "largest_model": largest_model["name"],
            "most_complex_model": most_complex_model["name"],
        },
        "papers": results,
        "pagination": {
            "skip": skip,
            "limit": limit,
            "has_more": has_more,
            "next_skip": skip + len(results) if has_more else None,
        },
    }

    return res


# ---------------------------------------------------------------------------
# GET /api/papers/upload-url  — presigned R2 PUT URL for direct client upload
# IMPORTANT: must be registered BEFORE GET /papers/{paper_id} to avoid 422
# ---------------------------------------------------------------------------


@router.get("/papers/{paper_id}")
def get_paper_details(
    paper_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_optional_user),
):
    p = db.query(Paper).filter(Paper.id == paper_id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Paper not found")
    _assert_paper_readable(p, current_user)

    title, arch_type, status, support_level = get_paper_info(p)
    flops_analysis = p.flops_analysis or {}

    modules_summary = []
    for m in p.modules:
        modules_summary.append(
            {
                "id": m.id,
                "order_index": m.order_index,
                "layer_name": m.layer_name,
                "module_type": m.module_type,
                "explanation": m.explanation,
                "tensor_flow": m.tensor_flow,
                "graph_nodes": m.graph_nodes,
                "flops_context": m.flops_context,
            }
        )

    from backend.repositories.paper_repository import paper_preview_chunks

    ingestion_data = (p.architecture_graph or {}).get("ingestion", {})
    return {
        "metadata": {
            "id": p.id,
            "title": title,
            "full_title": p.title,
            "authors": p.authors,
            "abstract": p.abstract,
            "visibility": p.visibility,
            "uploaded_by": p.uploaded_by,
            "created_at": p.created_at.isoformat() if p.created_at else None,
            "architecture_type": arch_type,
            "status": status,
            "source_filename": ingestion_data.get("source_filename"),
            "figure_count": ingestion_data.get("figure_count", 0),
            "equation_count": ingestion_data.get("equation_count", 0),
        },
        "module_summary": modules_summary,
        "architecture_statistics": {
            "depth": flops_analysis.get("depth", 0),
            "node_count": len(p.architecture_graph.get("nodes", [])) if p.architecture_graph else 0,
            "edge_count": len(p.architecture_graph.get("edges", [])) if p.architecture_graph else 0,
        },
        "architecture_graph": p.architecture_graph or {"nodes": [], "edges": []},
        "flops": flops_analysis.get("total_flops_score", 0),
        "parameter_count": flops_analysis.get("total_params_estimate", 0),
        "ingestion": ingestion_data,
        "chunks": [
            {
                "id": chunk.id,
                "section": chunk.section,
                "page": chunk.page,
                "chunk_type": chunk.chunk_type,
                "text": chunk.text,
            }
            for chunk in paper_preview_chunks(db, p.id)
        ],
        "generated_code_source": p.generated_code_source,
        "generated_code_compiled": p.generated_code_compiled,
        "generation_status": p.generation_status,
        "verification_report": p.verification_report,
        "evidence": (p.verification_report or {}).get("evidence", {}),
        "last_generation_error": p.last_generation_error,
    }


MAX_SIZE = 20 * 1024 * 1024  # 20 MB hard cap

_VALID_VISIBILITY = {"public", "unlisted", "private"}


# ---------------------------------------------------------------------------
# POST /api/papers/confirm-upload  — confirm direct upload, queue processing
# ---------------------------------------------------------------------------


class ConfirmUploadRequest(BaseModel):
    key: str = Field(..., max_length=2048)
    paper_name: str = Field(..., max_length=500)
    visibility: str = "public"
    terms_accepted: bool = False
    file_size_bytes: int = 0


# ---------------------------------------------------------------------------
# GET /api/papers/{paper_id}/download  — presigned R2 download URL (1h expiry)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# PATCH /api/papers/{id}/visibility  — change visibility (P0, ownership req.)
# ---------------------------------------------------------------------------


class VisibilityUpdate(BaseModel):
    visibility: str


# ---------------------------------------------------------------------------
# DELETE /api/papers/{id}  — delete own paper, R2 object, free quota (P1)
# ---------------------------------------------------------------------------


@router.delete("/papers/{paper_id}", status_code=200)
def delete_paper(
    paper_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    from backend.models import User as _User

    paper = db.query(Paper).filter_by(id=paper_id).first()
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")
    if paper.uploaded_by != current_user.id and not current_user.is_admin:
        raise HTTPException(status_code=403, detail="Not your paper")

    # Free storage quota
    if paper.file_size_bytes and paper.uploaded_by:
        owner = db.query(_User).filter_by(id=paper.uploaded_by).first()
        if owner:
            owner.storage_bytes_used = max(
                0, (owner.storage_bytes_used or 0) - paper.file_size_bytes
            )

    # Delete R2 object (best-effort)
    try:
        from backend.services import storage_service

        if paper.r2_key:
            storage_service.cleanup(f"r2://{paper.r2_key}")
    except Exception:
        pass

    db.delete(paper)
    db.commit()
    return {"deleted": True, "paper_id": paper_id}


# ---------------------------------------------------------------------------
# POST /api/papers/{id}/flag  — user reports a paper for review (P1)
# ---------------------------------------------------------------------------


class PaperFlagRequest(BaseModel):
    reason: str = Field(default="inappropriate", max_length=500)


# ---------------------------------------------------------------------------
# GET /api/papers/{id}/similar  — architecture-type similarity (P2)
# ---------------------------------------------------------------------------


class PaperAskRequest(BaseModel):
    question: str = Field(..., max_length=10000)
