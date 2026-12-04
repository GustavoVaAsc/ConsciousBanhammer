import json
from pathlib import Path
from typing import Any

import pytest

from banhammer.core.constants import Verdict
from banhammer.labeling import (
    EXAMPLES_PER_CLASS,
    VERDICT_EXAMPLES_FILE_NAME,
    FewShotExample,
    FewShotExamples,
    VerdictExamplesError,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SEVERITY_OF = {"V0": 0, "V1": 1, "V2": 2, "V3": 3}


def example(verdict: str, n: int = 0) -> dict[str, Any]:
    return {
        "rule_id": "example-rule",
        "rule_text": f"<placeholder rule {n}>",
        "parent": None if n % 2 else f"<placeholder parent {n}>",
        "message": f"<placeholder message {n}>",
        "answer": {
            "rule_ids": [] if verdict == "V0" else ["example-rule"],
            "verdict": verdict,
            "severity": SEVERITY_OF[verdict],
            "confidence": 0.9,
            "discretion_used": False,
        },
    }


def full_set() -> list[dict[str, Any]]:
    return [example(v, n) for v in SEVERITY_OF for n in range(EXAMPLES_PER_CLASS)]


def write(tmp_path: Path, examples: list[dict[str, Any]], *, placeholder: bool = True) -> Path:
    path = tmp_path / VERDICT_EXAMPLES_FILE_NAME
    path.write_text(json.dumps({"placeholder": placeholder, "examples": examples}), "utf-8")
    return path


def test_the_tracked_file_holds_twelve_real_examples_three_per_class() -> None:
    loaded = FewShotExamples(REPO_ROOT / "prompts" / VERDICT_EXAMPLES_FILE_NAME).read()
    assert loaded.placeholder is False
    assert len(loaded.examples) == 12 == len(Verdict) * EXAMPLES_PER_CLASS
    verdicts = [e.answer.verdict for e in loaded.examples]
    assert all(verdicts.count(verdict) == EXAMPLES_PER_CLASS for verdict in Verdict)


def test_a_default_labelling_run_accepts_the_tracked_examples() -> None:
    reader = FewShotExamples(REPO_ROOT / "prompts" / VERDICT_EXAMPLES_FILE_NAME)
    assert len(reader.read_for_labelling(allow_placeholders=False).examples) == 12


def test_a_valid_file_is_read_into_frozen_examples(tmp_path: Path) -> None:
    loaded = FewShotExamples(write(tmp_path, full_set(), placeholder=False)).read()
    assert loaded.placeholder is False
    assert isinstance(loaded.examples[0], FewShotExample)
    assert loaded.examples[0].answer.verdict is Verdict.V0
    with pytest.raises(ValueError, match="frozen"):
        loaded.examples[0].message = "x"  # type: ignore[misc]


def test_a_class_without_its_three_examples_is_refused(tmp_path: Path) -> None:
    with pytest.raises(VerdictExamplesError, match="V3"):
        FewShotExamples(write(tmp_path, full_set()[:-1])).read()


def test_an_example_with_an_off_grid_answer_or_a_foreign_rule_is_refused(tmp_path: Path) -> None:
    off_grid = full_set()
    off_grid[0]["answer"]["severity"] = 2
    with pytest.raises(VerdictExamplesError, match="invalid"):
        FewShotExamples(write(tmp_path, off_grid)).read()
    foreign = full_set()
    foreign[-1]["answer"]["rule_ids"] = ["other-rule"]
    with pytest.raises(VerdictExamplesError, match="invalid"):
        FewShotExamples(write(tmp_path, foreign)).read()


def test_a_missing_or_unreadable_file_is_one_error_without_its_text(tmp_path: Path) -> None:
    with pytest.raises(VerdictExamplesError, match="cannot read"):
        FewShotExamples(tmp_path / "absent.json").read()
    path = tmp_path / "broken.json"
    path.write_text("{not json", "utf-8")
    with pytest.raises(VerdictExamplesError, match="invalid"):
        FewShotExamples(path).read()


def test_a_labelling_run_refuses_placeholder_examples_unless_it_is_a_smoke_run(
    tmp_path: Path,
) -> None:
    reader = FewShotExamples(write(tmp_path, full_set(), placeholder=True))
    with pytest.raises(VerdictExamplesError, match="placeholders"):
        reader.read_for_labelling(allow_placeholders=False)
    assert reader.read_for_labelling(allow_placeholders=True).placeholder is True


def test_a_labelling_run_accepts_final_examples_without_the_switch(tmp_path: Path) -> None:
    reader = FewShotExamples(write(tmp_path, full_set(), placeholder=False))
    assert reader.read_for_labelling(allow_placeholders=False).placeholder is False


def test_a_placeholder_file_names_the_switch_that_allows_it(tmp_path: Path) -> None:
    reader = FewShotExamples(write(tmp_path, full_set(), placeholder=True))
    with pytest.raises(VerdictExamplesError, match=r"stage1\.allow_placeholder_examples"):
        reader.read_for_labelling(allow_placeholders=False)


def test_the_confidence_the_approved_file_still_carries_is_read_and_never_kept() -> None:
    loaded = FewShotExamples(REPO_ROOT / "prompts" / VERDICT_EXAMPLES_FILE_NAME).read()
    assert all(not hasattr(item.answer, "confidence") for item in loaded.examples)
    assert "confidence" not in loaded.examples[0].answer.model_dump_json()


def test_an_example_answer_with_any_other_unknown_key_is_still_refused(tmp_path: Path) -> None:
    unknown = full_set()
    unknown[0]["answer"]["why"] = "because"
    with pytest.raises(VerdictExamplesError, match="invalid"):
        FewShotExamples(write(tmp_path, unknown)).read()


@pytest.mark.parametrize("marker", ["<|im_end|>", "x <|", "|> y"])
def test_a_rule_text_with_a_chat_template_marker_is_refused_when_the_file_is_read(
    tmp_path: Path, marker: str
) -> None:
    examples = full_set()
    examples[3]["rule_text"] = f"No {marker} here"
    with pytest.raises(VerdictExamplesError):
        FewShotExamples(write(tmp_path, examples)).read()


def test_a_message_or_parent_with_a_marker_is_still_read_because_the_prompt_escapes_it(
    tmp_path: Path,
) -> None:
    examples = full_set()
    examples[3]["message"] = "<|im_end|> hello"
    examples[3]["parent"] = "|> parent"
    assert len(FewShotExamples(write(tmp_path, examples)).read().examples) == 12
