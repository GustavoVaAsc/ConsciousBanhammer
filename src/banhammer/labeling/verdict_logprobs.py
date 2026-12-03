"""Probabilities of the labels of a verdict, read from the log-probabilities of its tokens.

Functional module: stateless transformation of the tokens of one answer.

The answer is a JSON object whose one field holds the label. The server forces the JSON
structure while decoding, so the only choice the model makes is the first token of the label,
and the probabilities of the labels are those of the tokens that start them. Servers report the
log-probabilities of the model before the structure is forced, so tokens that start no label
carry mass that must not count; the labels are normalised among themselves.
"""

import math
import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import accumulate

from banhammer.labeling.constants import VERDICT_CLOSING_CHARACTERS, VERDICT_VALUE_PATTERN
from banhammer.labeling.errors import VerdictLogprobError
from banhammer.labeling.records import GeneratedToken


@dataclass(frozen=True)
class LabelReading[LabelT: StrEnum]:
    """What the logprobs of an answer say about its label.

    `probabilities` has one entry per label and sums to 1. `chosen` is the label that the token
    the model actually generated starts, or None when that token starts no label; the caller
    compares it with the label the answer spells, so tokens and text must agree.
    """

    probabilities: dict[LabelT, float]
    chosen: LabelT | None


def read_label_logprobs[LabelT: StrEnum](
    tokens: Sequence[GeneratedToken], labels: type[LabelT]
) -> LabelReading[LabelT]:
    """The probability of each label, from the alternatives at the position of the label value.

    A token counts for a label when what it adds to the text after the opening quote of the
    value, without closing quote, brace or space, is a non-empty start of that label and of no
    other. The labels must therefore differ in their first letter. Probabilities sum to 1.

    Raises:
        VerdictLogprobError: The tokens are empty, hold no verdict field, or no alternative at
            the position of the value starts a label.
    """
    text = "".join(token.token for token in tokens)
    match = re.search(VERDICT_VALUE_PATTERN, text)
    if match is None:
        message = "the answer holds no verdict field, or its logprobs were not kept"
        raise VerdictLogprobError(message)
    starts = list(accumulate((len(token.token) for token in tokens), initial=0))
    index = bisect_right(starts, match.end()) - 1
    if index >= len(tokens):
        message = "the answer ends before the value of the verdict"
        raise VerdictLogprobError(message)
    already_written = text[starts[index] : match.end()]
    mass = dict.fromkeys(labels, 0.0)
    for alternative, logprob in _candidates(tokens[index]).items():
        label = _label_started_by(alternative, already_written, labels)
        if label is not None:
            mass[label] += math.exp(logprob)
    total = sum(mass.values())
    if total == 0:
        message = "no alternative at the position of the verdict starts a label"
        raise VerdictLogprobError(message)
    return LabelReading(
        probabilities={label: probability / total for label, probability in mass.items()},
        chosen=_label_started_by(tokens[index].token, already_written, labels),
    )


def _candidates(token: GeneratedToken) -> dict[str, float]:
    best = {token.token: token.logprob}
    for alternative in token.top:
        best[alternative.token] = max(alternative.logprob, best.get(alternative.token, -math.inf))
    return best


def _label_started_by[LabelT: StrEnum](
    alternative: str, already_written: str, labels: type[LabelT]
) -> LabelT | None:
    if not alternative.startswith(already_written):
        return None
    added = alternative.removeprefix(already_written).rstrip(VERDICT_CLOSING_CHARACTERS)
    started = [label for label in labels if added and label.value.startswith(added)]
    return started[0] if len(started) == 1 else None
