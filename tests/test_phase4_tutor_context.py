import json

from core.agents.tutor_context import clean_context, context_message, normalize_history


def test_context_limits_and_unknown_fields():
    assert clean_context({"code": "x" * 5000, "secret": "hidden"}) == {"code": "x" * 4000}


def test_grounding_uses_selected_paper():
    calls = []

    def lookup(paper_id, section):
        calls.append((paper_id, section))
        return "verified abstract"

    data = json.loads(context_message({"paper_id": 42}, "paper", {"lookup_paper_section": lookup}))
    assert calls == [(42, "abstract")]
    assert data["paper_evidence"]["lookup_paper_section"] == "verified abstract"


def test_history_excludes_internal_protocol():
    assert normalize_history(
        [
            {"role": "system", "content": "internal"},
            {"role": "tool", "content": "secret"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ]
    ) == [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]

