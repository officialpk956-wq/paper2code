"""Send one explicitly labeled test to a configured Slack webhook; no production failure."""
import argparse
import json
import os
import uuid
from urllib.parse import urlsplit
import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    args = parser.parse_args()
    url = os.environ.get("P2C_PRODUCTION_SLACK_WEBHOOK", "")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "hooks.slack.com" or not parsed.path.startswith("/services/") or parsed.query or parsed.fragment:
        print(json.dumps({"status": "blocked", "reason": "approved Slack webhook required"}))
        return 1
    marker = uuid.uuid4().hex
    try:
        r = requests.post(url, json={"text": "Paper2Code TEST ONLY - production destination verification. No incident. Receipt: " + marker}, timeout=10, allow_redirects=False)
    except requests.RequestException:
        print(json.dumps({"status": "failed", "reason": "transport failure"}))
        return 1
    accepted = r.status_code == 200 and r.text.strip() == "ok"
    print(json.dumps({"status": "awaiting_receipt_confirmation" if accepted else "failed",
                      "http_status": r.status_code, "receipt": marker}))
    return int(not accepted)


if __name__ == "__main__":
    raise SystemExit(main())
