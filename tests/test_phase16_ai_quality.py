import json

import pytest

from core.ai_quality import evidence_summary, quality_assessment, sandbox_result, strict_json_object
from core.evidence_tracking import build_evidence_map


@pytest.mark.parametrize(
    "raw", ["[]", '{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":1e999}']
)
def test_reject_invalid_model_json(raw):
    with pytest.raises(
        ValueError, match="Expected JSON object|Duplicate JSON key|Non-finite JSON number"
    ):
        strict_json_object(raw)


def test_valid_json():
    assert (
        strict_json_object('{"layers":[{"params":{"channels":64}}]}')["layers"][0]["params"][
            "channels"
        ]
        == 64
    )


@pytest.mark.parametrize(
    ("changes", "exit_code", "duplicate"),
    [
        ({"output_shape": None}, 0, False),
        ({"output_shape": [1, 5, 1]}, 0, False),
        ({"output_shape": [1, 4]}, 0, False),
        ({"finite": False}, 0, False),
        ({"ok": "true"}, 0, False),
        ({}, 1, False),
        ({}, 0, True),
        ({"output_shape": [True, 5]}, 0, False),
    ],
)
def test_sandbox_false_success_rejected(changes, exit_code, duplicate):
    payload = {"ok": True, "finite": True, "output_shape": [1, 5], "class_name": "Model", **changes}
    line = "__PAPER2CODE_RESULT__" + json.dumps(payload)
    assert (
        sandbox_result(
            {"exit_code": exit_code, "stdout": line + "\n" + line if duplicate else line}, 5
        )
        is None
    )


def test_valid_sandbox_result():
    payload = {"ok": True, "finite": True, "output_shape": [1, 5], "class_name": "Model"}
    assert (
        sandbox_result({"exit_code": 0, "stdout": "__PAPER2CODE_RESULT__" + json.dumps(payload)}, 5)
        == payload
    )


def test_citation_cannot_change_number_or_use_unrelated_quote():
    chunks = [
        {
            "id": 1,
            "page": 2,
            "text": "The network uses 64 channels in its first convolution and 8 heads.",
        }
    ]
    spec = {"channels": 128, "heads": 8, "other": 16, "good": 64}
    quotes = {
        "channels": "The network uses 64 channels in its first convolution",
        "heads": "The network uses 64 channels in its first convolution and 9 heads.",
        "other": "The network uses 64 channels in its first convolution",
        "good": "The network uses 64 channels in its first convolution",
    }
    evidence = build_evidence_map(spec, chunks, complete=lambda _: json.dumps(quotes))
    assert evidence_summary(evidence) == {
        "cited": 1,
        "inferred": 3,
        "default": 0,
        "total": 4,
        "citation_coverage": 0.25,
    }


@pytest.mark.parametrize(
    ("source", "score", "expected"),
    [("skeleton", 1, "needs_review"), ("builder", 0.5, "needs_review"), ("llm", 0.9, "success")],
)
def test_quality_gate(source, score, expected):
    result = quality_assessment(
        {
            "passed": True,
            "checks": dict.fromkeys(("syntax", "exec", "forward"), True),
            "fidelity": {"score": score, "status": "scored"},
        },
        source,
    )
    assert result["status"] == expected
    assert result["research_reproduction_verified"] is False


def test_segmentation_output_contract():
    payload = {"ok": True, "finite": True, "output_shape": [1, 2, 64, 64], "class_name": "UNet"}
    result = {"exit_code": 0, "stdout": "__PAPER2CODE_RESULT__" + json.dumps(payload)}
    assert sandbox_result(result, 2, segmentation=True) == payload
    assert sandbox_result(result, 3, segmentation=True) is None
