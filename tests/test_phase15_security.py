import json
import time

import jwt
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.models import Base, Paper, User
from backend.modules.auth.dependencies import get_current_user
from backend.modules.security.jwt_rotation import JWT_ACTIVE_KEY_ID, get_key_ring
from backend.services.paper_access import public_paper_by_id
from backend.services.review_privacy import public_review_cases


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add(User(id=1, name="Test", email="test@example.invalid", token_version=2))
        db.add_all(
            [
                Paper(id=1, title="Private", visibility="private"),
                Paper(id=2, title="Public", visibility="public"),
            ]
        )
        db.commit()
        yield db
    engine.dispose()


@pytest.mark.parametrize("secret", ["short", 12345, None, "change_in_production" * 3])
def test_reject_weak_key_ring(monkeypatch, secret):
    monkeypatch.setenv("JWT_KEY_RING", json.dumps({JWT_ACTIVE_KEY_ID: secret}))
    with pytest.raises(RuntimeError, match="JWT key ring"):
        get_key_ring()


@pytest.mark.parametrize(
    "changes",
    [
        {"type": "refresh"},
        {"user_id": True},
        {"user_id": "1"},
        {"token_version": True},
        {"token_version": 1},
        {"sub": "wrong@example.invalid"},
        {"exp": 1},
        {"aud": "wrong"},
    ],
)
def test_reject_invalid_access_claims(db, monkeypatch, changes):
    secret = "test-only-key-" * 4
    monkeypatch.setenv("JWT_KEY_RING", json.dumps({JWT_ACTIVE_KEY_ID: secret}))
    payload = {
        "sub": "test@example.invalid",
        "user_id": 1,
        "token_version": 2,
        "type": "access",
        "iss": "paper2code-auth",
        "aud": "paper2code-app",
        "iat": int(time.time()),
        "exp": int(time.time()) + 60,
    }
    valid = jwt.encode(payload, secret, algorithm="HS256", headers={"kid": JWT_ACTIVE_KEY_ID})
    assert get_current_user(valid, db).id == 1
    invalid = jwt.encode(
        {**payload, **changes}, secret, algorithm="HS256", headers={"kid": JWT_ACTIVE_KEY_ID}
    )
    with pytest.raises(HTTPException) as exc:
        get_current_user(invalid, db)
    assert exc.value.status_code == 401


def test_private_paper_not_recommended(db):
    assert public_paper_by_id(db, 1) is None
    assert public_paper_by_id(db, 2).title == "Public"


def test_review_never_passes_hidden_or_legacy_harness():
    spec = {
        "entry_kind": "io",
        "forward_ref": "SECRET",
        "cases": [
            {"kind": "hidden", "stdin": "SECRET", "expected_stdout": "SECRET"},
            {"kind": "sample", "stdin": "public", "expected_stdout": "answer", "harness": "SECRET"},
        ],
    }
    assert public_review_cases(spec) == [{"input": "public", "expected_output": "answer"}]
    assert public_review_cases([{"input": "SECRET"}]) == []


def test_expired_rotated_refresh_cannot_use_grace(db):
    from datetime import datetime, timedelta

    from backend.modules.auth.models import UserSession
    from backend.modules.auth.repositories.session_repository import hash_token
    from backend.modules.auth.services.session_service import SessionService

    UserSession.__table__.create(db.get_bind(), checkfirst=True)
    now = datetime.utcnow()
    db.add(
        UserSession(
            id="expired",
            user_id=1,
            refresh_token_hash=hash_token("test-refresh"),
            ip_address="127.0.0.1",
            user_agent="test",
            expires_at=now - timedelta(seconds=1),
            revoked=True,
            rotated_at=now,
        )
    )
    db.commit()
    service = SessionService(db)
    # Audit persistence is orthogonal; do not create unrelated test tables.
    service.audit_service.log = lambda **kwargs: None
    with pytest.raises(HTTPException) as exc:
        service.rotate_session("test-refresh", "127.0.0.1", "test")
    assert exc.value.status_code == 401
    assert db.get(User, 1).token_version == 3
    assert db.query(UserSession).count() == 1
