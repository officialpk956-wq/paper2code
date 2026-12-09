"""Bounded release identity/readiness gate. Never modifies deployed state."""
import argparse
import json
import re
import time
from urllib.parse import urlsplit

import requests


def validate_origin(base):
    parsed = urlsplit(base)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username or
            parsed.password or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise ValueError("HTTPS origin required")
    return base.rstrip("/")


def verify(base, channel, revision=None, timeout=600, *, get=requests.get, clock=time.monotonic, sleep=time.sleep):
    base = validate_origin(base)
    if channel not in ("staging", "production") or (revision is not None and not re.fullmatch("[0-9a-f]{40}", revision)):
        raise ValueError("Invalid release identity")
    deadline = clock() + timeout
    consecutive = 0
    observed = None
    while clock() < deadline:
        try:
            responses = [get(base + path, timeout=5, allow_redirects=False,
                             headers={"Cache-Control": "no-cache"}) for path in
                         ("/api/health/release", "/api/health/ready", "/api/health/celery")]
            if any(r.status_code != 200 for r in responses):
                raise ValueError("Unhealthy")
            identity, ready, worker = [r.json() for r in responses]
            sha = identity.get("revision", "")
            if (identity.get("channel") != channel or not re.fullmatch("[0-9a-f]{40}", sha)
                    or (revision is not None and sha != revision)
                    or ready.get("ready") is not True or worker.get("ready") is not True):
                raise ValueError("Unverified")
            consecutive = consecutive + 1 if observed == sha else 1
            observed = sha
            if consecutive >= 3:
                return {"status": "passed", "channel": channel, "revision": sha, "samples": consecutive}
        except (requests.RequestException, ValueError, TypeError, AttributeError):
            consecutive = 0
            observed = None
        sleep(min(5, max(0, deadline - clock())))
    raise TimeoutError("Release did not stabilize")


def main():
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", choices=["staging", "production"], required=True)
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    try:
        if not 1 <= args.timeout <= 900:
            raise ValueError("Invalid timeout")
        if not args.discover and not os.getenv("P2C_RELEASE_SHA"):
            raise ValueError("Missing revision")
        result = verify(os.environ["P2C_RELEASE_URL"], args.channel,
                        None if args.discover else os.environ["P2C_RELEASE_SHA"], args.timeout)
    except (KeyError, ValueError, TimeoutError) as exc:
        result = {"status": "failed", "error_type": type(exc).__name__}
    print(json.dumps(result))
    return int(result["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
