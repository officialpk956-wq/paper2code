"""Synthetic metrics and in-memory webhook receiver, isolated test network only."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

lock = Lock()
state = {'age': 0, 'events': []}

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        with lock:
            if self.path == '/metrics':
                data = '\n'.join(['p2c_durable_metrics_available 1',
                    'p2c_api_memory_limit_bytes 536870912', 'p2c_api_cpu_limit_cores 1',
                    'process_resident_memory_bytes 100000000', 'process_cpu_seconds_total 1',
                    f'p2c_outbox_oldest_pending_seconds {state["age"]}']) + '\n'
                self.reply(200, data.encode(), 'text/plain; version=0.0.4')
            elif self.path == '/events':
                self.reply(200, json.dumps(state['events']).encode())
            else:
                self.reply(404, b'{}')
    def do_POST(self):
        if self.path not in ('/age', '/alerts'):
            self.reply(404, b'{}'); return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 1000000:
                raise ValueError('invalid size')
            payload = json.loads(self.rfile.read(length))
            with lock:
                if self.path == '/age':
                    assert payload['age'] in (0, 400, 1000)
                    state['age'] = payload['age']
                else:
                    for alert in payload['alerts']:
                        state['events'].append({'name': alert['labels']['alertname'], 'status': alert['status']})
                    state['events'] = state['events'][-1000:]
            self.reply(200, b'{}')
        except (ValueError, KeyError, TypeError, AssertionError):
            self.reply(400, b'{}')
    def reply(self, status, body, content_type='application/json'):
        self.send_response(status); self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *args): pass

if __name__ == '__main__':
    ThreadingHTTPServer(('0.0.0.0', 8000), Handler).serve_forever()
