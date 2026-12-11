import json

CONTEXT_LIMITS = {
    "architecture": 200,
    "title": 200,
    "domain": 200,
    "topic": 200,
    "paper_id": 32,
    "module_id": 100,
    "layer_name": 200,
    "module_title": 200,
    "concept": 200,
    "problem_slug": 200,
    "mode": 40,
    "hint_level": 40,
    "code": 4000,
    "error": 1000,
    "tensor_shape": 200,
}


def clean_context(data):
    return {
        key: str(value)[:limit]
        for key, limit in CONTEXT_LIMITS.items()
        if (value := data.get(key)) is not None and isinstance(value, (str, int))
    }


def normalize_history(history):
    turns = []
    for message in history:
        if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            turns.append({"role": message["role"], "content": content[:8000]})
    return turns[-6:]


def context_message(data, context_type, callbacks):
    context = clean_context(data)
    evidence = {}
    paper_id = context.get("paper_id", "")
    if paper_id.isascii() and paper_id.isdigit() and len(paper_id) <= 10:
        for name, args in (
            ("lookup_paper_section", {"paper_id": int(paper_id), "section": "abstract"}),
            ("get_architecture_facts", {"paper_id": int(paper_id)}),
        ):
            if name in callbacks:
                evidence[name] = str(callbacks[name](**args))[:4000]
    return json.dumps(
        {"context_type": str(context_type)[:100], "workspace": context, "paper_evidence": evidence},
        ensure_ascii=False,
    )


def teaching_instruction(data):
    mode = clean_context(data).get("mode", "")
    if mode == "debug":
        level = clean_context(data).get("hint_level", "1")
        return {
            "1": "Identify the likely misconception and ask a diagnostic question. No patch.",
            "2": "Explain the relevant invariant and suggest a small test. No complete patch.",
            "3": "Give pseudocode for the failing step, not a complete solution.",
        }.get(level, "Give a conceptual hint, not a complete solution.")
    if mode == "math":
        return "Define notation, derive the equation line by line, and provide a small numerical example and shape check."
    return "Explain concepts step by step; distinguish evidence from inference."

