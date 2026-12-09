"""Disposable broker probe; registered only by the acceptance worker."""
import os
import sys
from uuid import uuid4
from redis import Redis
from backend.celery_app import celery_app as app
from backend.tasks.dojo_tasks import run_dojo_submission_task

assert run_dojo_submission_task.acks_late and run_dojo_submission_task.reject_on_worker_lost

@app.task(bind=True, acks_late=True, reject_on_worker_lost=True, name='acceptance.recovery')
def recovery(self, key):
    with Redis.from_url(os.environ['REDIS_URL']) as redis:
        attempt = redis.incr(key)
        redis.expire(key, 600)
    if attempt == 1:
        os._exit(71)  # kill only the disposable prefork child before ACK
    return {'attempt': attempt, 'redelivered': bool(self.request.delivery_info.get('redelivered'))}

if __name__ == '__main__':
    key = 'acceptance:recovery:' + uuid4().hex
    with Redis.from_url(os.environ['REDIS_URL']) as redis:
        try:
            result = recovery.apply_async(args=[key], queue='acceptance-recovery')
            assert result.get(timeout=120) == {'attempt': 2, 'redelivered': True}
            assert redis.get(key) == b'2'
            print('REDELIVERY PASS: prefork child lost; same task redelivered and completed')
        finally:
            redis.delete(key)
