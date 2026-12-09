from types import SimpleNamespace

import pytest

from backend.config import DatabaseSettings, PaperSettings, RedisSettings
from backend.schemas.tasks import TaskStatusResponse
from backend.services.paper_presentation import get_paper_info, safe_dict, safe_list
from backend.services.task_access import can_read_task


def test_typed_configuration():
    assert DatabaseSettings.from_env({}).pool_size == 20
    assert PaperSettings.from_env({"STORAGE_QUOTA_MB": "2"}).storage_limit_bytes == 2 * 1024 * 1024
    with pytest.raises(ValueError, match="DB_POOL_SIZE"):
        DatabaseSettings.from_env({"DB_POOL_SIZE": "0"})
    config = RedisSettings.from_env({"REDIS_URL": "rediss://:secret@fake.invalid/0"})
    assert config.sessions == config.broker
    assert "secret" not in repr(config)


def test_paper_presentation_does_not_require_app():
    assert safe_dict('{"x":1}') == {"x": 1}
    assert safe_list("[1,2]") == [1, 2]
    assert safe_dict("malformed") == {}
    assert get_paper_info(SimpleNamespace(title="ResNet", architecture_graph={}))[1] == "CNN"


def test_task_contract_and_access():
    task = SimpleNamespace(user_id=1)
    assert can_read_task(task, 1)
    assert not can_read_task(task, 2)
    assert can_read_task(task, 2, True)
    result = TaskStatusResponse(id="1", status="completed", type="paper.codegen")
    assert result.model_dump()["result"] is None
