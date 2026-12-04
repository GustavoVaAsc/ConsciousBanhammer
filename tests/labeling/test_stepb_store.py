from pathlib import Path

from banhammer.labeling import StepBStore


def test_the_report_name_carries_model_provider_prompt_and_scope(tmp_path: Path) -> None:
    store = StepBStore(tmp_path)
    full = store.report_path("qwen/qwen3.5-397b-a17b", "parasail/fp8", "abc123", None)
    smoke = store.report_path("qwen/qwen3.5-397b-a17b", "parasail/fp8", "abc123", 5)
    assert full.name == "stepb_bakeoff_qwen-qwen3.5-397b-a17b_parasail-fp8_abc123_all.json"
    assert smoke.name == "stepb_bakeoff_qwen-qwen3.5-397b-a17b_parasail-fp8_abc123_first5.json"
    assert full.parent == tmp_path


def test_a_name_with_path_characters_stays_one_file_name_in_the_directory(tmp_path: Path) -> None:
    path = StepBStore(tmp_path).report_path("../x/y", "a/b", "abc123", None)
    assert path.parent == tmp_path
    assert "/" not in path.name
