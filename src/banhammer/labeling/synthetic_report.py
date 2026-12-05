"""Counts the checked and screened examples of a run into the records of its report.

Functional module: stateless counting of examples into the records of the report.
"""

from collections import Counter
from collections.abc import Callable, Sequence

from banhammer.labeling.constants import DROP_PRECEDENCE, PanelOutcome, ScreenReason
from banhammer.labeling.synthetic_outcomes import CheckedExample
from banhammer.labeling.synthetic_records import DroppedExample, GroupCounts, SyntheticExample
from banhammer.labeling.synthetic_screen import ScreenedOut


def group_counts(checked: Sequence[CheckedExample], screened: Sequence[ScreenedOut]) -> GroupCounts:
    """How many of the examples were kept, screened out for each reason or dropped for each."""
    outcomes = Counter(item.drop_reason for item in checked)
    reasons = Counter(item.reason for item in screened)
    kept = sum(item.kept for item in checked)
    examples = len(checked) + len(screened)
    return GroupCounts(
        examples=examples,
        kept=kept,
        dropped=examples - kept,
        screened_out={reason: reasons[reason] for reason in ScreenReason},
        dropped_by_reason={reason: outcomes[reason] for reason in DROP_PRECEDENCE},
    )


def counts_by(
    checked: Sequence[CheckedExample],
    screened: Sequence[ScreenedOut],
    key: Callable[[SyntheticExample], str],
) -> dict[str, GroupCounts]:
    """The counts of each group of the examples, grouped by `key` of the example, sorted by it."""
    examples = [*(item.example for item in checked), *(item.example for item in screened)]
    names = sorted({key(example) for example in examples})
    return {
        name: group_counts(
            [item for item in checked if key(item.example) == name],
            [item for item in screened if key(item.example) == name],
        )
        for name in names
    }


def count_outcomes(outcomes: Sequence[PanelOutcome]) -> dict[PanelOutcome, int]:
    """How many times each outcome occurs, every outcome listed."""
    counted = Counter(outcomes)
    return {outcome: counted[outcome] for outcome in PanelOutcome}


def dropped_of(
    examples: Sequence[SyntheticExample],
    checked: Sequence[CheckedExample],
    screened: Sequence[ScreenedOut],
) -> list[DroppedExample]:
    """The examples of `examples` that were not kept, in their order, with why each was not."""
    left_out = {item.example.example_id: item.reason for item in screened}
    asked = {item.example.example_id: item for item in checked if not item.kept}
    dropped: list[DroppedExample] = []
    for example in examples:
        name = example.example_id
        if name in left_out:
            dropped.append(
                DroppedExample(example_id=name, screened=left_out[name], lead=None, second=None)
            )
        elif name in asked:
            dropped.append(
                DroppedExample(
                    example_id=name, screened=None, lead=asked[name].lead, second=asked[name].second
                )
            )
    return dropped
