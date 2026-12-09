"""Only explicitly public examples may enter AI review prompts."""


def public_review_cases(spec):
    if not isinstance(spec, dict):
        return []  # legacy harness contents are private
    cases = []
    for case in spec.get("cases", []):
        if not isinstance(case, dict) or case.get("kind") != "sample":
            continue
        cases.append(
            {
                "input": case.get("stdin") if spec.get("entry_kind") == "io" else case.get("args"),
                "expected_output": case.get("expected_stdout")
                if spec.get("entry_kind") == "io"
                else case.get("expected"),
            }
        )
        if len(cases) == 3:
            break
    return cases
