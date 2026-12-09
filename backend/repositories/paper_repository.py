"""Bounded, authorization-aware catalogue queries."""

from sqlalchemy import case, func, or_, select
from sqlalchemy.orm import load_only

from backend.models import Paper, PaperChunk, PaperModule


def catalogue_page(db, *, user_id=None, q=None, domain=None, skip=0, limit=100, ranked_ids=()):
    count = (
        select(func.count(PaperModule.id))
        .where(PaperModule.paper_id == Paper.id)
        .correlate(Paper)
        .scalar_subquery()
    )
    query = db.query(Paper, count.label("module_count")).options(
        load_only(
            Paper.id,
            Paper.title,
            Paper.authors,
            Paper.abstract,
            Paper.visibility,
            Paper.uploaded_by,
            Paper.created_at,
            Paper.architecture_graph,
            Paper.flops_analysis,
            raiseload=True,
        )
    )
    visible = Paper.visibility != "private"
    if user_id is not None:
        visible = or_(visible, Paper.uploaded_by == user_id)
    query = query.filter(visible)
    if q and ranked_ids:
        query = query.filter(Paper.id.in_(ranked_ids)).order_by(
            case({pid: i for i, pid in enumerate(ranked_ids)}, value=Paper.id)
        )
    elif q:
        query = query.filter(
            or_(
                Paper.title.icontains(q, autoescape=True),
                Paper.abstract.icontains(q, autoescape=True),
                Paper.authors.icontains(q, autoescape=True),
            )
        )
    if domain:
        classification = Paper.architecture_graph["classification"].as_string()
        family = Paper.architecture_graph["model_family"].as_string()
        arch = case(
            (classification != "", classification),
            (family.in_(("cnn", "resnet")), "CNN"),
            (family == "unet", "Encoder-Decoder"),
            (family == "transformer", "Transformer"),
            (Paper.title.ilike("%resnet%"), "CNN"),
            (Paper.title.ilike("%transformer%"), "Transformer"),
            (or_(Paper.title.ilike("%u-net%"), Paper.title.ilike("%unet%")), "Encoder-Decoder"),
            else_="Unknown",
        )
        query = query.filter(arch.icontains(domain, autoescape=True))
    rows = query.order_by(Paper.id.asc()).offset(skip).limit(limit + 1).all()
    return rows[:limit], len(rows) > limit


def paper_preview_chunks(db, paper_id, limit=50):
    return (
        db.query(PaperChunk)
        .filter(PaperChunk.paper_id == paper_id)
        .order_by(PaperChunk.id)
        .limit(limit)
        .all()
    )
