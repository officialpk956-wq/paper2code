"""Read readiness from inside the disposable API container."""
import urllib.error
import urllib.request

try:
    with urllib.request.urlopen('http://localhost:8000/api/health/ready', timeout=5) as response:
        print(response.status)
except urllib.error.HTTPError as exc:
    print(exc.code)
except (urllib.error.URLError, TimeoutError):
    # Transport failure is not an HTTP 503 and must never satisfy an outage assertion.
    print("UNREACHABLE")
