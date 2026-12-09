"""Opt-in live Phase 22 checks. Run from a network-enabled trusted host.
Only synthetic inputs; no secrets, prompts, or provider response bodies in evidence.
"""
import argparse
import ast
import io
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def synthetic_pdf():
    import fitz
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(40, 40, 550, 750),
            'Abstract\nSynthetic fully connected network for a regression test.\n'
            'Method\nInput is a batch of four features. Apply a linear projection '
            'from 4 to 2 features (in_features=4, out_features=2), followed by ReLU. Output is two features. '
            'No convolution, recurrence, attention or pooling is used.\n'
            'Experiments\nInput shape (1, 4); output shape (1, 2).', fontsize=11)
        return doc.tobytes()


def groq():
    from core.paper_to_code_generator import PaperToCodeGenerator
    from core.llm_transport import capture_llm_trace
    with capture_llm_trace() as trace:
        result = PaperToCodeGenerator().from_pdf(io.BytesIO(synthetic_pdf()), 'SyntheticProjection')
    code = result['code']
    assert result['code_source'] != 'skeleton', 'Skeleton fallback is not live acceptance'
    assert result['verification_report']['passed'], 'Generated code did not pass validation'
    assert result['verification_report'].get('output_shape') == [1, 2], 'Unexpected output shape'
    tree = ast.parse(code)
    def correct_linear(node):
        if not isinstance(node, ast.Call):
            return False
        if getattr(node.func, 'attr', getattr(node.func, 'id', None)) != 'Linear':
            return False
        keywords = {kw.arg: kw.value for kw in node.keywords}
        dims = [node.args[i] if len(node.args) > i else keywords.get(key)
                for i, key in enumerate(('in_features', 'out_features'))]
        return all(isinstance(x, ast.Constant) for x in dims) and [x.value for x in dims] == [4, 2]
    assert any(correct_linear(n) for n in ast.walk(tree)), 'Expected Linear(4, 2) not found'
    assert any(isinstance(n, (ast.Attribute, ast.Name)) and getattr(n, 'attr', getattr(n, 'id', '')).lower() == 'relu' for n in ast.walk(tree)), 'ReLU absent'
    assert trace and all(str(r['requested_model']).startswith('groq/') and not r['error_type'] and r['served_model'] for r in trace), 'No successful Groq provenance'
    return {'calls': len(trace), 'scope': 'synthetic PDF to extracted architecture and validated generated code; dimension and activation checks'}


def e2b():
    from backend.services.dojo_grading import grade
    spec = {'version': 2, 'entry_kind': 'function', 'entry': 'twice', 'checker': 'exact', 'cases': [
        {'name': 'sample', 'kind': 'sample', 'args': [3], 'expected': 6},
        {'name': 'hidden', 'kind': 'hidden', 'args': [-2], 'expected': -4}]}
    good = grade(spec, 'def twice(x): return 2*x')
    bad = grade(spec, 'def twice(x): return x')
    assert good['passed'] and good['num_passed'] == 2
    assert not bad['passed'] and bad['total'] == 2 and bad['num_passed'] == 0
    return {'correct_cases': 2, 'incorrect_submission_rejected': True}


def tutor():
    from core.agents.agentic_tutor import AgenticTutor
    from core.llm_transport import capture_llm_trace
    agent = AgenticTutor({})
    with capture_llm_trace() as trace:
        response, history = agent.ask('What is the output feature count of a linear layer from 4 to 2 features? Answer with the number and a brief explanation.', [], 'architecture', {}, None)
        followup, history = agent.ask('What was the output feature count in my previous question?', history, 'architecture', {}, None)
    assert all('2' in r['answer'] or 'two' in r['answer'].lower() for r in (response, followup))
    assert len(history) >= 4 and trace and all(str(r['requested_model']).startswith('groq/') and not r['error_type'] for r in trace)
    return {'turns': 2, 'calls': len(trace)}


def staging():
    import requests
    base = os.environ['P2C_STAGING_URL'].rstrip('/')
    parsed = urlsplit(base)
    assert parsed.scheme == 'https' and parsed.hostname and not parsed.username and not parsed.password and not parsed.query and not parsed.fragment
    expected_sha = os.environ['P2C_RELEASE_SHA']
    import re
    assert re.fullmatch(r"[0-9a-f]{40}", expected_sha), 'Invalid release SHA'
    assert parsed.path in ('', '/'), 'Staging URL must be an origin'
    token = os.environ['P2C_STAGING_TOKEN']
    headers = {'Authorization': 'Bearer ' + token}
    def call(method, path, **kwargs):
        response = requests.request(method, base + path, timeout=30, allow_redirects=False, **kwargs)
        assert 200 <= response.status_code < 300, f'HTTP {response.status_code}'
        return response.json()
    release = {'channel': 'staging', 'revision': expected_sha}
    deadline = time.monotonic() + 600
    while True:
        try:
            if call('GET', '/api/health/release') == release and call('GET', '/api/health/ready').get('ready') is True and call('GET', '/api/health/celery').get('ready') is True:
                break
        except (requests.RequestException, AssertionError, ValueError):
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError('Staging release identity mismatch')
        time.sleep(5)
    assert call('GET', '/api/health/ready').get('ready') is True
    assert call('GET', '/api/health/celery').get('ready') is True
    call('GET', '/api/auth/me', headers=headers)
    answer = call('POST', '/api/tutor/messages', headers=headers, json={'context_type': 'architecture', 'context_data': {}, 'query': 'What is 4 minus 2?'})
    assert answer.get('session_id') and str(answer.get('answer', '')).strip()
    assert '2' in answer['answer'] or 'two' in answer['answer'].lower()
    upload = call('POST', '/api/papers/upload', headers=headers, data={'terms_accepted': 'true', 'visibility': 'private'}, files={'file': ('phase22-synthetic.pdf', synthetic_pdf(), 'application/pdf')})
    task = str(upload['task_id'])
    assert task and all(c.isalnum() or c in '-_' for c in task)
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        result = call('GET', '/api/tasks/' + task, headers=headers)
        if result.get('status') == 'completed':
            payload = result.get('result') or {}
            assert payload.get('generation_status') == 'success', 'Paper generation not verified'
            paper_id = payload.get('paper_id')
            assert type(paper_id) is int and paper_id > 0
            paper = call('GET', f'/api/papers/{paper_id}', headers=headers)
            assert paper.get('metadata', {}).get('visibility') == 'private'
            assert paper.get('verification_report', {}).get('passed') is True
            assert payload.get('code_source') != 'skeleton'
            assert call('GET', '/api/health/release') == release, 'Release changed during smoke test'
            return {'revision': expected_sha, 'readiness': True, 'authentication': True, 'tutor': True, 'private_pdf_task_completed': True, 'code_verified': True}
        assert result.get('status') not in {'failed', 'cancelled', 'error'}, 'Task failed'
        time.sleep(5)
    raise TimeoutError('Staging task did not complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='Authorize provider calls and synthetic staging writes')
    parser.add_argument('--check', choices=['groq', 'e2b', 'tutor', 'staging', 'all'], default='all')
    args = parser.parse_args()
    if not args.live:
        parser.error('--live required; may consume provider quota and create private staging records')
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    os.environ.update(LLM_PRIMARY_MODEL='groq/openai/gpt-oss-120b', LLM_FALLBACK_MODEL='', DOJO_ENGINE='e2b', LLM_RATE_LIMIT_RETRIES='0', LLM_MAX_CALLS_PER_JOB='8', LLM_REQUEST_TIMEOUT_SECONDS='60', LITELLM_TELEMETRY='False', OTEL_SDK_DISABLED='true', DO_NOT_TRACK='1')
    checks = {'groq': (groq, ['GROQ_API_KEY']), 'e2b': (e2b, ['E2B_API_KEY']), 'tutor': (tutor, ['GROQ_API_KEY']), 'staging': (staging, ['P2C_STAGING_URL', 'P2C_STAGING_TOKEN', 'P2C_RELEASE_SHA'])}
    evidence = {}
    for name, (fn, required) in checks.items():
        if args.check not in ('all', name):
            continue
        missing = [key for key in required if not os.getenv(key)]
        if missing:
            evidence[name] = {'status': 'blocked', 'missing': missing}
            continue
        started = time.monotonic()
        try:
            evidence[name] = {'status': 'passed', **fn()}
        except Exception as exc:
            evidence[name] = {'status': 'failed', 'error_type': type(exc).__name__, **({'check_failed': str(exc)} if isinstance(exc, AssertionError) and str(exc) in {'Skeleton fallback is not live acceptance', 'Generated code did not pass validation', 'Expected Linear(4, 2) not found', 'ReLU absent', 'No successful Groq provenance', 'Unexpected output shape'} else {})}
        evidence[name]['duration_seconds'] = round(time.monotonic() - started, 2)
    print(json.dumps(evidence, indent=2))
    return 0 if evidence and all(v['status'] == 'passed' for v in evidence.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
