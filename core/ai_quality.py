"""Conservative AI artifact checks; never execute generated source here."""

import json
import math


def strict_json_object(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Non-finite JSON number")
        return number

    data = json.loads(raw, object_pairs_hook=pairs, parse_float=finite, parse_constant=finite)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object")
    return data


def sandbox_diagnostic(result):
    """Parse one unambiguous terminal result, including failed runs."""
    prefix = "__PAPER2CODE_RESULT__"
    lines = [line for line in (result.get("stdout") or "").splitlines() if line.startswith(prefix)]
    if len(lines) != 1:
        return None
    try:
        parsed = strict_json_object(lines[0][len(prefix) :])
    except (ValueError, TypeError, RecursionError):
        return None
    return parsed


def sandbox_result(result, expected_classes=None, *, segmentation=False):
    """Require successful transport and a finite, correctly shaped result."""
    parsed = sandbox_diagnostic(result)
    if result.get("exit_code") != 0 or parsed is None:
        return None
    shape = parsed.get("output_shape")
    if parsed.get("ok") is not True or parsed.get("finite") is not True:
        return None
    if not isinstance(shape, list) or not shape or any(type(x) is not int or x <= 0 for x in shape):
        return None
    if segmentation:
        if (
            len(shape) != 4
            or shape[0] != 1
            or (expected_classes is not None and shape[1] != int(expected_classes))
        ):
            return None
    elif expected_classes is not None and shape != [1, int(expected_classes)]:
        return None
    if not isinstance(parsed.get("class_name"), str) or not parsed["class_name"].strip():
        return None
    return parsed


def quality_assessment(report, source):
    reasons = []
    if report.get("passed") is not True or not all(
        report.get("checks", {}).get(k) is True for k in ("syntax", "exec", "forward")
    ):
        reasons.append("execution_not_verified")
    if source == "skeleton":
        reasons.append("skeleton_only")
    fidelity = report.get("fidelity") or {}
    if fidelity.get("status") != "scored":
        reasons.append("fidelity_unscored")
    elif fidelity.get("score", 0) < 0.75:
        reasons.append("low_static_fidelity")
    return {
        "status": "needs_review" if reasons else "success",
        "reasons": reasons,
        "research_reproduction_verified": False,
    }


def evidence_summary(evidence):
    counts = dict.fromkeys(("cited", "inferred", "default"), 0)
    for item in evidence.values():
        if item.get("status") in counts:
            counts[item["status"]] += 1
    total = sum(counts.values())
    return {
        **counts,
        "total": total,
        "citation_coverage": round(counts["cited"] / total, 4) if total else 0.0,
    }
