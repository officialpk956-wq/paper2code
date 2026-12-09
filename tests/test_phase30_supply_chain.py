from scripts.verify_supply_chain import forbidden_path, lock_errors
import pytest
import base64


def test_phase30_lock_integrity():
    assert not lock_errors({"packages": {"": {}, "node_modules/demo": {
        "resolved": "https://registry.npmjs.org/demo/-/demo-1.0.0.tgz",
        "integrity": "sha512-" + base64.b64encode(bytes(64)).decode()}}})


@pytest.mark.parametrize("entry", [
    {"resolved": "http://registry.npmjs.org/demo", "integrity": "sha512-x"},
    {"resolved": "https://evil.invalid/demo", "integrity": "sha512-x"},
    {"resolved": "https://registry.npmjs.org/demo", "integrity": "sha1-x"},
    {"resolved": "https://secret@registry.npmjs.org/demo", "integrity": "sha512-x"},
])
def test_phase30_untrusted_lock(entry):
    assert lock_errors({"packages": {"": {}, "node_modules/demo": entry}})


@pytest.mark.parametrize("path", [".env", "folder/.env.production", "infra/observed.local.json", "tls/server.key"])
def test_phase30_secret_path(path):
    assert forbidden_path(path)


def test_phase30_safe_template():
    assert not forbidden_path(".env.docker.example")
    assert not forbidden_path("infra/topology.json")
    assert lock_errors({})
