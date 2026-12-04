"""What the two steps of the Stage-1 prompt are built with, besides their texts and examples."""

from pydantic import BaseModel, ConfigDict

from banhammer.labeling.constants import HitVariant
from banhammer.labeling.settings import JudgeModelSettings


class PromptSettings(BaseModel):
    """The judge, the crisis rules, the parent cut and the hit variant that both steps share.

    `crisis_rule_ids` are the rules shown with the crisis note (D40), `parent_max_characters`
    is how much of a parent is shown, cut from its start (D16), and `hit_variant` is how the hit
    detector of step A answers (`HitVariant`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    judge: JudgeModelSettings
    crisis_rule_ids: frozenset[str]
    parent_max_characters: int
    hit_variant: HitVariant
