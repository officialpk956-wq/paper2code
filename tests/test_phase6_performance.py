from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session
from starlette.requests import Request

from backend.middleware.metrics import _route_label
from backend.models import Base, Paper, PaperChunk, PaperModule
from backend.repositories.paper_repository import catalogue_page, paper_preview_chunks
from backend.repositories.task_repository import TaskRepository


def test_catalogue_queries_and_privacy(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'catalogue.db'}")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add_all(
            [
                Paper(
                    id=i,
                    title=f"Paper {i}",
                    visibility="public",
                    architecture_graph={"classification": "CNN" if i % 2 else "Transformer"},
                )
                for i in range(1, 196)
            ]
        )
        db.add_all(
            [PaperModule(paper_id=1, layer_name=f"layer {i}", module_type="conv") for i in range(5)]
        )
        db.add_all([PaperChunk(paper_id=1, text=str(i)) for i in range(80)])
        db.commit()
        statements = []
        event.listen(
            engine,
            "before_cursor_execute",
            lambda conn, cursor, statement, parameters, context, executemany: statements.append(
                statement
            ),
        )
        first, more = catalogue_page(db, limit=100)
        assert len(first) == 100 and more and first[0][1] == 5
        assert len(statements) == 1
        assert "generated_code_source" not in statements[0]
        second, more = catalogue_page(db, skip=100, limit=100)
        assert len(second) == 95 and not more
        assert {p.id for p, _ in first}.isdisjoint({p.id for p, _ in second})
        filtered, more = catalogue_page(db, domain="Transformer", limit=10)
        assert [p.id for p, _ in filtered] == list(range(2, 21, 2)) and more
        assert len(paper_preview_chunks(db, 1)) == 50
        db.get(Paper, 1).visibility = "private"
        db.get(Paper, 1).uploaded_by = 9
        db.commit()
        assert all(p.id != 1 for p, _ in catalogue_page(db)[0])
        assert catalogue_page(db, user_id=9)[0][0][0].id == 1
        assert catalogue_page(db, q="%_")[0] == []
    engine.dispose()


def test_only_one_concurrent_task_claim(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'claims.db'}")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        task_id = TaskRepository(db).create("paper").id

    def claim(_):
        with Session(engine) as db:
            return TaskRepository(db).set_running(task_id)

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(claim, range(100))) == 1
    engine.dispose()


def test_metrics_use_registered_route_not_user_input():
    request = Request({"type": "http", "path": "/arbitrary-secret-uuid", "headers": []})
    assert _route_label(request) == "unmatched"
    request.scope["route"] = SimpleNamespace(path="/api/tasks/{task_id}")
    assert _route_label(request) == "/api/tasks/{task_id}"
