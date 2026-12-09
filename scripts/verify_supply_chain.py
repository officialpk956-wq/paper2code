"""Local supply-chain policy checks; never prints secret contents."""
import base64
import binascii
import json
import subprocess
from pathlib import Path
from urllib.parse import urlsplit


def strong_integrity(value):
    for token in str(value).split():
        algorithm, _, encoded = token.partition("-")
        sizes = {"sha256": 32, "sha384": 48, "sha512": 64}
        if algorithm in sizes:
            try:
                if len(base64.b64decode(encoded, validate=True)) == sizes[algorithm]:
                    return True
            except (ValueError, binascii.Error):
                pass
    return False


def lock_errors(lock):
    errors = []
    packages = lock.get("packages")
    if not isinstance(packages, dict) or not packages or "" not in packages:
        return ["npm lockfile missing package inventory"]
    for name, entry in packages.items():
        if not name:
            continue
        if not isinstance(entry, dict):
            errors.append("invalid npm package entry")
            continue
        resolved = entry.get("resolved", "")
        parsed = urlsplit(resolved)
        if parsed.scheme != "https" or parsed.netloc != "registry.npmjs.org" or parsed.username or parsed.password or parsed.query or parsed.fragment:
            errors.append("non-approved npm package source")
        if not strong_integrity(entry.get("integrity", "")):
            errors.append("missing strong npm integrity")
    return sorted(set(errors))


def forbidden_path(path):
    name = Path(path).name.lower()
    return (name in (".env", ".env.local", ".env.docker.local") or
            (name.startswith(".env.") and not name.endswith(".example")) or
            name.endswith((".pem", ".key", ".p12", ".pfx")) or
            (path.startswith("infra/") and ".local." in name))


def main():
    root = Path(__file__).resolve().parents[1]
    errors = lock_errors(json.loads((root / "package-lock.json").read_text(encoding="utf-8")))
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    count = sum(forbidden_path(p) for p in files if p)
    if count:
        errors.append(f"{count} potentially sensitive tracked paths")
    print(json.dumps({"status": "failed" if errors else "passed", "errors": errors}))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
