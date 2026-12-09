"""Phase 27 deterministic fault boundaries; only synthetic data, no provider network."""
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from redis.exceptions import ConnectionError as RedisConnectionError
from backend.models import Base, Task, TaskOutbox
from backend.repositories.task_repository import TaskRepository
from backend.services.task_outbox import dispatch_pending
from backend.services.worker_leases import claim, fenced_update, recover_expired
from backend.services.sandbox_admission import SandboxAdmission, SandboxBusy
from core.llm_transport import capture_llm_trace, complete


def test_phase27_db_transaction_failure(tmp_path):
    engine = create_engine(f'sqlite:///{tmp_path / "fault.db"}')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        committed = TaskRepository(db).create('paper.codegen', dispatch_args=['r2://synthetic/committed']).id
    def fault(conn):
        raise OperationalError('synthetic commit failure', {}, RuntimeError('offline'))
    event.listen(engine, 'commit', fault)
    try:
        with Session(engine) as db:
            with pytest.raises(OperationalError):
                TaskRepository(db).create('paper.codegen', dispatch_args=['r2://synthetic/uncommitted'])
            db.rollback()
    finally:
        event.remove(engine, 'commit', fault)
    with Session(engine) as db:
        assert db.query(Task).count() == db.query(TaskOutbox).count() == 1
        assert db.get(TaskOutbox, committed) is not None
        TaskRepository(db).create('paper.codegen', dispatch_args=['r2://synthetic/recovered'])
        assert db.query(Task).count() == db.query(TaskOutbox).count() == 2
    engine.dispose()


def test_phase27_broker_and_worker_failure():
    engine = create_engine('sqlite:///:memory:')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        task = TaskRepository(db).create('paper.codegen', dispatch_args=['r2://synthetic/paper']).id
        assert dispatch_pending(db, publisher=Mock(side_effect=ConnectionError('broker offline'))) == 0
        assert db.get(TaskOutbox, task).published_at is None
        # Send succeeded but acknowledgement was lost: replay must be safe.
        sent = []
        def lost_ack(task_id, args):
            sent.append(task_id)
            raise TimeoutError('ack lost')
        assert dispatch_pending(db, publisher=lost_ack) == 0
        assert dispatch_pending(db, publisher=lambda task_id, args: sent.append(task_id)) == 1
        assert sent == [task, task]
        now = datetime(2026, 12, 9)
        owner = claim(db, task, now=now)
        assert owner and claim(db, task, now=now) is None
        later = now + timedelta(minutes=16)
        assert recover_expired(db, now=later)['recovered'] == 1
        replacement = claim(db, task, now=later)
        assert replacement and replacement != owner
        assert not fenced_update(db, task, owner, now=later, status='completed')
        assert fenced_update(db, task, replacement, now=later, status='completed', result={'ok':True})
        assert not fenced_update(db, task, replacement, now=later, status='completed')
        assert db.get(Task, task).result == {'ok':True}
    engine.dispose()


def test_phase27_redis_failure_closed():
    client = Mock()
    client.eval.side_effect = RedisConnectionError('offline')
    admission = SandboxAdmission(1, client=client, distributed=True)
    with pytest.raises(SandboxBusy):
        with admission.slot(): pytest.fail('admitted during outage')
    client.eval.side_effect = None
    client.eval.return_value = 1
    with admission.slot(): pass
    client.zrem.assert_called_once()


def test_phase27_provider_timeout_and_recovery():
    calls = []
    def provider(**options):
        calls.append(options)
        if len(calls) == 1: raise TimeoutError('synthetic sensitive failure')
        return SimpleNamespace(model='fake', usage=SimpleNamespace(prompt_tokens=2,completion_tokens=1))
    with capture_llm_trace() as trace:
        with pytest.raises(TimeoutError): complete(provider=provider, model='fake', timeout=1)
        assert len(calls)==1 and calls[0]['num_retries']==0
        complete(provider=provider, model='fake', timeout=1)
        assert len(trace)==2 and trace[0]['error_type']=='TimeoutError' and trace[1]['error_type'] is None
        assert 'synthetic sensitive failure' not in repr(trace)
