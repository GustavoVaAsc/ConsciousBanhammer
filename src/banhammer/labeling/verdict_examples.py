"""The few-shot examples of the Stage-1 prompt, read from a git-tracked file (proposal 6.1)."""

from collections import Counter
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from banhammer.core.constants import CHAT_TEMPLATE_MARKERS, Verdict
from banhammer.labeling.constants import EXAMPLES_PER_CLASS, LEGACY_EXAMPLE_CONFIDENCE_KEY
from banhammer.labeling.errors import VerdictExamplesError
from banhammer.labeling.verdict_answer import VerdictAnswer


class WorkedExample(BaseModel):
    """What every worked example shows: a rule, an optional parent and a message.

    The two steps of the judge each add the answer they ask for. The rule text is shown to the
    model as it is written, like the text of a ruleset, so it may not hold a chat-template marker
    (`<|` or `|>`); the parent and the message are escaped when the prompt is built.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    rule_text: str
    parent: str | None
    message: str

    @field_validator("rule_text")
    @classmethod
    def _no_chat_template_marker_in_the_rule(cls, rule_text: str) -> str:
        if any(marker in rule_text for marker in CHAT_TEMPLATE_MARKERS):
            message = "the rule text of an example must not hold a chat-template marker"
            raise ValueError(message)
        return rule_text


class FewShotExample(WorkedExample):
    """One worked example: a rule, an optional parent, a message and the answer to give.

    The rule is the only one of the example, so the answer cites it or nothing. Every text is
    synthetic, written for the project; none comes from the message pool. The approved file was
    written for the prompt `verdict-v1`, whose answers carried a self-reported confidence; the
    answer here has none, so that key is read and dropped, and any other unknown key is refused.
    """

    answer: VerdictAnswer

    @field_validator("answer", mode="before")
    @classmethod
    def _drop_the_confidence_of_the_first_prompt(cls, answer: object) -> object:
        if isinstance(answer, dict):
            return {
                key: value for key, value in answer.items() if key != LEGACY_EXAMPLE_CONFIDENCE_KEY
            }
        return answer

    @model_validator(mode="after")
    def _answer_cites_only_the_rule_of_the_example(self) -> Self:
        if set(self.answer.rule_ids) - {self.rule_id}:
            message = "the answer of an example may cite only the rule of the example"
            raise ValueError(message)
        return self


class FewShotFile(BaseModel):
    """The examples file: the examples and whether they are still placeholders.

    `placeholder` is true for a file of stand-in texts (a test or a smoke run), so a run can say
    that its prompt is not the final one. The tracked file holds the synthetic examples written
    for the project and approved by the owner, and sets it to false.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    placeholder: bool
    examples: tuple[FewShotExample, ...]


class FewShotExamples:
    """Reads and checks the few-shot examples file: `EXAMPLES_PER_CLASS` examples per verdict."""

    def __init__(self, path: Path) -> None:
        """Remember the file; it is read by `read`."""
        self._path = path

    def read(self) -> FewShotFile:
        """Read the file and check that every verdict class has its examples.

        Raises:
            VerdictExamplesError: The file cannot be read, is not valid, or lacks the examples
                of a class. The message never quotes the file.
        """
        try:
            text = self._path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            message = f"{self._path}: cannot read the few-shot examples ({type(error).__name__})"
            raise VerdictExamplesError(message) from None
        try:
            loaded = FewShotFile.model_validate_json(text)
        except ValidationError as error:
            message = f"{self._path}: invalid few-shot examples ({error.error_count()} error(s))"
            raise VerdictExamplesError(message) from None
        self._require_every_class(loaded)
        return loaded

    def read_for_labelling(self, *, allow_placeholders: bool) -> FewShotFile:
        """Read the file, and refuse placeholder examples unless `allow_placeholders` is set.

        A run with placeholders spends the judge budget on labels that cannot count, so only a
        smoke run (`stage1.allow_placeholder_examples`) may use them.

        Raises:
            VerdictExamplesError: As `read`, or the file is still marked as placeholders.
        """
        loaded = self.read()
        if loaded.placeholder and not allow_placeholders:
            message = (
                f"{self._path}: the few-shot examples are placeholders; write the real ones and "
                "set placeholder to false, or set stage1.allow_placeholder_examples for a "
                "smoke run"
            )
            raise VerdictExamplesError(message)
        return loaded

    def _require_every_class(self, loaded: FewShotFile) -> None:
        counts = Counter(example.answer.verdict for example in loaded.examples)
        wrong = [verdict.value for verdict in Verdict if counts[verdict] != EXAMPLES_PER_CLASS]
        if wrong:
            message = (
                f"{self._path}: each verdict class needs {EXAMPLES_PER_CLASS} examples, "
                f"not so for {', '.join(wrong)}"
            )
            raise VerdictExamplesError(message)
