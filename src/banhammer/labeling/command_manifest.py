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

    `invalid_rejected` and `invalid_exhausted` are candidates left null (see `AnswerSource`).
    `cache_calls_total` is what the call cache holds for this model, commit and prompt version,
    which is what the budget counts, and `calls_this_run` is what this run added to it.
    """

    prompt_version: str
    messages: int
    candidates: int
    bot_commands: int
    answered_from_cache: int
    answered_by_judge: int
    invalid_rejected: int
    invalid_exhausted: int
    sample_rows: int
    cache_calls_total: float
    calls_this_run: float
    transient_failures_this_run: int
