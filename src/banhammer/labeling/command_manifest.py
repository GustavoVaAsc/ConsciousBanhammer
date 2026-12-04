"""The manifest of the command filter: parameters and counts, never message text."""

from pydantic import BaseModel, ConfigDict

from banhammer.labeling.settings import JudgeModelSettings, LabelingSettings


class CommandProvenance(BaseModel):
    """The parameters a run was made with."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    judge: JudgeModelSettings
    labeling: LabelingSettings


class CommandManifest(CommandProvenance):
    """What a run did, in counts.

    `candidates_command_only`, `candidates_command_with_content` and `candidates_not_command`
    count the candidates by the class they were given; non-candidates are in none of them.
    `invalid_rejected` and `invalid_exhausted` are candidates left null (see `AnswerSource`).
    `candidates_emptied` is the part of `candidates_command_only` that the judge answered
    `command_with_content` and that had no text left once its bot invocation was cut off, so
    the source counts still match the judge's answers.
    `cache_calls_total` is what the call cache holds for this model, commit and prompt version,
    which is what the budget counts, and `calls_this_run` is what this run added to it.
    """

    prompt_version: str
    messages: int
    candidates: int
    candidates_command_only: int
    candidates_command_with_content: int
    candidates_not_command: int
    candidates_emptied: int
    answered_from_cache: int
    answered_by_judge: int
    invalid_rejected: int
    invalid_exhausted: int
    sample_rows: int
    cache_calls_total: float
    calls_this_run: float
    transient_failures_this_run: int
