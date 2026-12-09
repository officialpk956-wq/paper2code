"""Local-only Celery transport soak. Unique queue and broker namespace; no application tasks."""
import os, sys, time, json, subprocess
from uuid import uuid4
from celery import Celery
from redis import Redis
from pathlib import Path

URL = 'redis://127.0.0.1:6387/15'
RUN = os.environ.get('P2C_PROBE_RUN', '')
def app_for(run):
    app = Celery('probe', broker=URL, backend=URL)
    app.conf.update(broker_transport_options={'global_keyprefix': run + ':'}, result_backend_transport_options={'global_keyprefix': run + ':'}, worker_prefetch_multiplier=1, task_acks_late=True, task_reject_on_worker_lost=True, task_serializer='json', accept_content=['json'], result_expires=300, worker_enable_remote_control=False)
    @app.task(name='probe.work')
    def work(i):
        time.sleep(.05)
        from scripts.phase25_memory_probe import memory
        return {'value': i*i, 'pid': os.getpid(), **memory()}
    return app, work

if RUN:
    app, work = app_for(RUN)

def collect_results(backend, jobs, timeout=300, interval=.25):
    """Poll durable result keys in batches, independent of pub/sub timing."""
    pending = {job.id: backend.get_key_for_task(job.id) for job in jobs}
    completed = {}
    deadline = time.monotonic() + timeout
    while pending:
        ids = list(pending)
        for task_id, raw in zip(ids, backend.mget([pending[i] for i in ids])):
            if raw is None:
                continue
            meta = backend.decode_result(raw)
            if meta['status'] == 'SUCCESS':
                completed[task_id] = meta['result']
                del pending[task_id]
            elif meta['status'] in ('FAILURE', 'REVOKED'):
                raise RuntimeError(f'Task {task_id} ended in {meta["status"]}')
        if pending:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'{len(completed)}/{len(jobs)} results received; {len(pending)} pending')
            time.sleep(interval)
    return [completed[job.id] for job in jobs]


def main():
    run = 'p2c-soak-' + uuid4().hex
    app, work = app_for(run)
    env = {k: os.environ[k] for k in ('SYSTEMROOT', 'WINDIR', 'PATH', 'TEMP', 'TMP', 'COMSPEC', 'PATHEXT') if k in os.environ}
    env.update(P2C_PROBE_RUN=run, PYTHONPATH=str(Path(__file__).resolve().parents[1]), LITELLM_TELEMETRY='False', OTEL_SDK_DISABLED='true', DO_NOT_TRACK='1')
    # Separate process, thread pool on Windows; no production task imports.
    p = subprocess.Popen([sys.executable, '-m', 'celery', '-A', 'scripts.phase25_celery_soak:app', 'worker', '-P', 'threads', '-c', '4', '-Q', run, '--without-gossip', '--without-mingle', '--without-heartbeat', '--loglevel=WARNING'], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client = Redis.from_url(URL)
    results = []
    try:
        time.sleep(5)
        assert p.poll() is None, 'worker did not start'
        warmup = work.apply_async(args=[-1], queue=run)
        baseline = collect_results(app.backend, [warmup], timeout=60)[0]
        warmup.forget()
        start = time.monotonic()
        for batch in range(6):
            t = time.monotonic()
            jobs = [work.apply_async(args=[i], queue=run) for i in range(batch*400, (batch+1)*400)]
            values = collect_results(app.backend, jobs)
            assert [v['value'] for v in values] == [i*i for i in range(batch*400, (batch+1)*400)]
            assert all(v['pid'] == baseline['pid'] for v in values)
            for job in jobs:
                job.forget()
            print(f'Batch {batch+1}/6: {len(jobs)} results verified', file=sys.stderr, flush=True)
            results.append({'tasks': len(jobs), 'seconds': round(time.monotonic()-t,2), 'rss_mib': values[-1]['rss_mib'], 'peak_rss_mib': max(v['peak_rss_mib'] for v in values)})
        elapsed = time.monotonic()-start
        print(json.dumps({'status':'passed','tasks':2400,'seconds':round(elapsed,2),'tasks_per_second':round(2400/elapsed,2),'worker_pid':baseline['pid'],'baseline_rss_mib':baseline['rss_mib'],'batches':results}, indent=2))
    finally:
        p.terminate(); p.wait(timeout=30)
        for key in client.scan_iter(match=run+':*'):
            client.delete(key)
        client.close()
        app.close()

if __name__ == '__main__':
    main()
