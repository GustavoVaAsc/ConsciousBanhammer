import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from banhammer.labeling import CommandClass

LABELS_PATH = (
    Path(__file__).resolve().parents[2] / "review" / "messages" / ("command_review_labels.jsonl")
)
ROWS_PER_ROUND = {"review-round-1": 60, "review-round-2": 81, "review-round-3": 41}


class CommandReviewLabel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    message_id: str = Field(pattern=r"^discord:[0-9a-f]{16}:[0-9a-f]{12}$")
    label: CommandClass
    origin: Literal["review-round-1", "review-round-2", "review-round-3"]


def read_labels() -> list[CommandReviewLabel]:
    lines = LABELS_PATH.read_text(encoding="utf-8").splitlines()
    return [CommandReviewLabel.model_validate_json(line) for line in lines]


def test_every_row_is_an_id_a_class_and_an_origin_and_nothing_else() -> None:
    labels = read_labels()
    assert Counter(label.origin for label in labels) == ROWS_PER_ROUND
    assert all(
        set(json.loads(line)) == {"message_id", "label", "origin"}
        for line in LABELS_PATH.read_text(encoding="utf-8").splitlines()
    )


def test_the_ids_are_unique_and_the_labels_are_values_of_the_class_enum() -> None:
    labels = read_labels()
    assert len({label.message_id for label in labels}) == len(labels)
    assert {label.label for label in labels} == set(CommandClass)
    assert all(label.message_id.startswith("discord:") for label in labels)
