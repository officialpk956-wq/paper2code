import pytest
from unittest.mock import patch
from backend.models import Paper, User, LearnerProgress, AssessmentAttempt, DojoSubmission, Problem
from backend.modules.auth.security.hashing import hash_password as get_password_hash
import uuid
import random

def get_token(client, db_session, user_email="test@test.com"):
    # Create user if not exists
    user = db_session.query(User).filter_by(email=user_email).first()
    if not user:
        user = User(
            name="Test User",
            email=user_email,
            hashed_password=get_password_hash("pwd"),
        )
        db_session.add(user)
        db_session.commit()
    resp = client.post("/api/auth/login", data={"username": user_email, "password": "pwd"})
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}, user

from core.agents.learning_path_agent import LearningPath, LearningStep

@patch("core.agents.learning_path_agent._client.chat.completions.create")
def test_learning_path_success(mock_create, client, db_session):
    headers, user = get_token(client, db_session)
    
    prog = LearnerProgress(learner_id=str(user.id), entity_type="architecture", entity_id="resnet", status="completed")
    db_session.add(prog)
    
    att = AssessmentAttempt(learner_id=str(user.id), assessment_type="quiz", is_correct=False, architecture="vit")
    db_session.add(att)
    
    db_session.commit()
    
    mock_create.return_value = LearningPath(
        steps=[LearningStep(step=1, type="concept", title="test", reason="test")],
        reasoning="strategy"
    )
    
    resp = client.get("/api/me/learning-path", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert "steps" in data
    assert len(data["steps"]) == 1
    assert data["reasoning"] == "strategy"

@patch("core.agents.learning_path_agent._client.chat.completions.create")
def test_learning_path_unauthorized(mock_create, client):
    resp = client.get("/api/me/learning-path")
    assert resp.status_code == 401

@patch("core.agents.learning_path_agent._client.chat.completions.create")
def test_learning_path_invalid_json(mock_create, client, db_session):
    headers, user = get_token(client, db_session, f"test2_{uuid.uuid4()}@test.com")
    
    mock_create.side_effect = Exception("ValidationError")
    resp = client.get("/api/me/learning-path", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["steps"] == []
    assert "Could not generate" in data["reasoning"]


from core.agents.research_rag_agent import PaperAnswer

@patch("core.agents.research_rag_agent._client.chat.completions.create")
def test_ask_paper_success(mock_create, client, db_session):
    headers, user = get_token(client, db_session, f"test3_{uuid.uuid4()}@test.com")
    
    paper_id_1 = random.randint(10000, 99999)
    paper_id_2 = random.randint(10000, 99999)
    
    p1 = Paper(id=paper_id_1, title="Attention is All You Need", abstract="Transformer", visibility="public", uploaded_by=user.id)
    p2 = Paper(id=paper_id_2, title="BERT Pre-training", abstract="Bidirectional", visibility="public", uploaded_by=user.id)
    db_session.add_all([p1, p2])
    db_session.commit()

    from backend.models import PaperChunk
    chunk = PaperChunk(paper_id=p1.id, page=3, text='The input has 512 dimensions.')
    db_session.add(chunk)
    db_session.commit()

    mock_create.return_value = PaperAnswer(answer="This is a great paper. References included.", referenced_papers=[123], cited_chunk_ids=[chunk.id])
    
    resp = client.post(
        f"/api/papers/{p1.id}/ask", 
        json={"question": "What is attention?"},
        headers=headers
    )
    
    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"] == "This is a great paper. References included."
    assert isinstance(data["referenced_papers"], list)
    prompt = mock_create.call_args.kwargs['messages'][1]['content']
    assert 'The input has 512 dimensions.' in prompt
    assert 'page 3' in prompt

def test_ask_paper_not_found(client, db_session):
    headers, _ = get_token(client, db_session, f"test4_{uuid.uuid4()}@test.com")
    resp = client.post("/api/papers/999999/ask", json={"question": "hello?"}, headers=headers)
    assert resp.status_code == 404

def test_ask_paper_private_unauthorized(client, db_session):
    headers, user = get_token(client, db_session, f"test5_{uuid.uuid4()}@test.com")
    
    other_user = User(name="Other", email=f"other_{uuid.uuid4()}@test.com", hashed_password=get_password_hash("pwd"))
    db_session.add(other_user)
    db_session.commit()
    
    paper_id = random.randint(10000, 99999)
    p = Paper(id=paper_id, title="Private", visibility="private", uploaded_by=other_user.id)
    db_session.add(p)
    db_session.commit()
    
    # User 5 trying to ask about other_user's private paper
    resp = client.post(f"/api/papers/{p.id}/ask", json={"question": "hello?"}, headers=headers)
    assert resp.status_code == 403
