"""The `synthetic_check` section of `params.yaml` and the views of other sections it reads."""

from pathlib import Path
from typing import Self

from pydantic import ConfigDict, Field, model_validator

from banhammer.core.settings import SettingsModel
from banhammer.labeling.constants import MAX_CONCURRENCY, HitVariant
from banhammer.labeling.errors import HostedLabellingNotApprovedError


class SyntheticCheckLocationSettings(SettingsModel):
    """The one `synthetic_check` key a downstream stage reads: where the kept examples are."""

    model_config = ConfigDict(extra="ignore")

    output_dir: Path


class SyntheticCheckSettings(SyntheticCheckLocationSettings):
    """The `synthetic_check` section: which synthetic examples the hosted panel confirms (D43).

    `input_dir` holds the owner's synthetic examples and `output_dir` the kept examples, the
    dropped ids and the metrics. An `example_limit` of N makes the run a smoke test of the first
    N examples of the file, in file order, and the kept file holds only those; null checks all.
    `lead_model` and `second_model` are ids of `stepb_bakeoff.candidates`, whose pins they use;
    an example is kept only when both give its verdict and cite its rule, so the order only
    names the two models in the report. `concurrency` is how many examples are asked at once,
    one per thread (at most `MAX_CONCURRENCY`). The stage sends the examples, which are private,
    to OpenRouter, so it does nothing until the owner sets `send_pairs_to_openrouter` to true
    (`require_approval`).
    """

    model_config = ConfigDict(extra="forbid")

    input_dir: Path
    example_limit: int | None = Field(gt=0)
    lead_model: str = Field(min_length=1)
    second_model: str = Field(min_length=1)
    concurrency: int = Field(gt=0, le=MAX_CONCURRENCY)
    send_pairs_to_openrouter: bool

    def require_approval(self) -> None:
        """Return when the owner has switched on the sending of the examples to OpenRouter.

        Raises:
            HostedLabellingNotApprovedError: The switch is off.
        """
        if not self.send_pairs_to_openrouter:
            message = (
                "the synthetic check sends the synthetic examples to OpenRouter and is off: set "
                "synthetic_check.send_pairs_to_openrouter to true in params.yaml to run it"
            )
            raise HostedLabellingNotApprovedError(message)

    @model_validator(mode="after")
    def _the_two_models_are_different(self) -> Self:
        if self.lead_model == self.second_model:
            message = "lead_model and second_model must be different models"
            raise ValueError(message)
        return self


class HostedLedgerSettings(SettingsModel):
    """The `labeling` keys a hosted stage that reads no pool text reads.

    `cache_dir` holds the hosted call cache, the dollar ledger, and `max_invalid_share` and
    `max_consecutive_invalid` are the two limits on items a hosted model leaves unanswered. The
    view ignores the other keys of the section.
    """

    model_config = ConfigDict(extra="ignore")

    cache_dir: Path
    max_invalid_share: float = Field(ge=0, le=1)
    max_consecutive_invalid: int = Field(gt=0)


class VerdictPromptSettings(SettingsModel):
    """The `stage1` keys that build the Step-B prompt, so its version is that of Stage 1.

    `prompts_dir` holds the few-shot examples (and `allow_placeholder_examples` lets a smoke run
    use placeholders), `parent_max_characters` is the longest parent shown and `hit_variant` is
    in the hash of the version. The view ignores the other keys of the section.
    """

    model_config = ConfigDict(extra="ignore")

    prompts_dir: Path
    parent_max_characters: int = Field(gt=0)
    allow_placeholder_examples: bool
    hit_variant: HitVariant
