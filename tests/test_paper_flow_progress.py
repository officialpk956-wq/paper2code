from unittest.mock import patch

from core.paper_to_code_generator import PaperToCodeGenerator


def test_pipeline_reports_stages_when_the_work_starts():
    generator = PaperToCodeGenerator()
    stages = []
    config = {
        "name": "TestModel",
        "layers": [{"type": "conv2d", "params": {}}, {"type": "linear", "params": {}}],
        "connections": [["layer_0", "layer_1"]],
    }

    def extract(*args, **kwargs):
        assert stages == ["analyzing"]
        return config

    def generate(*args, **kwargs):
        assert stages == ["analyzing", "diagram", "generating"]
        return "class Model: pass", "builder"

    with (
        patch.object(generator.config_extractor, "extract_from_text", side_effect=extract),
        patch.object(generator, "_generate_code", side_effect=generate),
        patch.object(generator, "validate_generated_code", return_value={"passed": True}),
    ):
        result = generator._run_pipeline("Architecture excerpt", "TestModel", progress=stages.append)
    assert result["generation_status"] == "needs_review"  # mocked forward check is incomplete
    assert stages == ["analyzing", "diagram", "generating"]


def test_failed_structure_extraction_does_not_claim_later_stages_are_complete():
    generator = PaperToCodeGenerator()
    stages = []
    with (
        patch.object(generator.config_extractor, "extract_from_text", return_value={}),
        patch("core.paper_to_code_generator.extract_architecture", return_value={}),
    ):
        import pytest

        with pytest.raises(ValueError, match="No architecture"):
            generator._run_pipeline("Unusable excerpt", "unknown", progress=stages.append)
    assert stages == ["analyzing"]
