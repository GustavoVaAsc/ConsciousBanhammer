import os
from pathlib import Path

import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import (
    API_KEY_VARIABLE,
    JUDGE_SECTION,
    LABELING_SECTION,
    Budget,
    CallCache,
    CommandClass,
    CommandPrompt,
    CommandVerdict,
    JudgeClient,
    JudgeModelSettings,
    LabelingSettings,
    VllmJudgeBackend,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_the_local_judge_answers_the_command_question_in_the_schema(tmp_path: Path) -> None:
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
    settings = LabelingSettings.model_validate(document[LABELING_SECTION])
    judge_model = JudgeModelSettings.model_validate(document[JUDGE_SECTION])
    backend = VllmJudgeBackend(settings, os.environ.get(API_KEY_VARIABLE))
    cache = CallCache(tmp_path / "calls.jsonl")
    client = JudgeClient(backend, cache, Budget(10), settings)
    prompt = CommandPrompt(judge_model.model, judge_model.revision)
    command = client.ask(prompt.request("-p despacito"), CommandVerdict)
    with_content = client.ask(prompt.request(".t buenos dias a todos"), CommandVerdict)
    speech = client.ask(prompt.request("?que hora es en madrid"), CommandVerdict)
    assert command.parsed.command_class is CommandClass.COMMAND_ONLY
    assert with_content.parsed.command_class is CommandClass.COMMAND_WITH_CONTENT
    assert speech.parsed.command_class is CommandClass.NOT_COMMAND
    backend.close()
