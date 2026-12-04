"""What the two steps of the Stage-1 prompt are built with, besides their texts and examples."""

from pydantic import BaseModel, ConfigDict

from banhammer.labeling.settings import JudgeModelSettings


class PromptSettings(BaseModel):
    """The judge, the crisis rules and the parent cut that both steps of `verdict-v2` share.

    `crisis_rule_ids` are the rules shown with the crisis note (D40) and `parent_max_characters`
    is how much of a parent is shown, cut from its start (D16).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    judge: JudgeModelSettings
    crisis_rule_ids: frozenset[str]
    parent_max_characters: int
