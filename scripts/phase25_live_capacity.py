"""Bounded opt-in provider/staging capacity checks; synthetic inputs and aggregate evidence only."""
import argparse, json, os, sys, time, math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def benchmark(fn, count, concurrency):
    start = time.monotonic()
    def attempt(i):
        t = time.monotonic()
        try:
            return {'seconds': time.monotonic()-t, **fn(i), 'ok': True, 'elapsed': time.monotonic()-t}
        except Exception as exc:
            return {'ok': False, 'error': type(exc).__name__, 'elapsed': time.monotonic()-t}
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        rows = list(executor.map(attempt, range(count)))
    elapsed = time.monotonic()-start
    latencies = sorted(r['elapsed'] for r in rows)
    report = {'requests': count, 'concurrency': concurrency, 'successes': sum(r['ok'] for r in rows), 'seconds': round(elapsed,3), 'requests_per_second': round(count/elapsed,2), 'p50_ms': round(latencies[math.ceil(count*.5)-1]*1000,2), 'p95_ms': round(latencies[math.ceil(count*.95)-1]*1000,2), 'errors': [r['error'] for r in rows if not r['ok']]}
    return report, rows


def ai():
    from core.llm_transport import complete, capture_llm_trace
    def call(i):
        with capture_llm_trace() as trace:
            response = complete(model='groq/openai/gpt-oss-120b', messages=[{'role':'user','content': 'Answer with just the number: what is 4 minus 2?'}], max_tokens=256, timeout=30, num_retries=0)
        assert trace and trace[0]['served_model'] and not trace[0]['error_type']
        assert '2' in (response.choices[0].message.content or '')
        return {k: trace[0][k] for k in ('prompt_tokens','completion_tokens','cost_usd')}
    report, rows = benchmark(call, 12, 2)
    for key in ('prompt_tokens','completion_tokens','cost_usd'):
        values = [r.get(key) for r in rows]
        report[key] = sum(values) if all(isinstance(v,(float,int)) for v in values) else None
    return report


def staging():
    import requests
    base = os.environ['P2C_STAGING_URL'].rstrip('/')
    parsed = urlsplit(base)
    assert parsed.scheme == 'https' and parsed.hostname and not parsed.username and not parsed.password and not parsed.query and not parsed.fragment and not parsed.path
    expected = {'channel':'staging','revision':os.environ['P2C_RELEASE_SHA']}
    def release():
        r = requests.get(base+'/api/health/release', timeout=10, allow_redirects=False)
        assert r.status_code == 200 and r.json() == expected
    release()
    def call(i):
        r = requests.get(base+'/api/auth/me', headers={'Authorization':'Bearer '+os.environ['P2C_STAGING_TOKEN']}, timeout=10, allow_redirects=False)
        assert r.status_code == 200 and r.json().get('id')
        return {}
    report, _ = benchmark(call, 100, 4)
    release()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--check',choices=['ai','staging'],required=True)
    args=parser.parse_args()
    if not args.live: parser.error('--live required')
    os.environ.update(LITELLM_TELEMETRY='False', OTEL_SDK_DISABLED='true', DO_NOT_TRACK='1')
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1]/'.env')
    required = ['GROQ_API_KEY'] if args.check=='ai' else ['P2C_STAGING_URL','P2C_STAGING_TOKEN','P2C_RELEASE_SHA']
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        print(json.dumps({'status':'blocked','missing':missing})); return 1
    try:
        report = (ai if args.check=='ai' else staging)()
        report['status'] = 'passed' if report['successes']==report['requests'] and (args.check!='staging' or report['p95_ms']<=1000) and (args.check!='ai' or all(report[k] is not None for k in ('cost_usd','prompt_tokens','completion_tokens'))) else 'failed'
    except Exception as exc:
        report = {'status':'failed','error_type':type(exc).__name__}
    print(json.dumps(report,indent=2)); return int(report['status']!='passed')

if __name__=='__main__': raise SystemExit(main())
