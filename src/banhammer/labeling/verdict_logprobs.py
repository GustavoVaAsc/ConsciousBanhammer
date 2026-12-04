"""Probabilities of the labels of a verdict, read from the log-probabilities of its tokens.

Functional module: stateless transformation of the tokens of one answer.

The answer is a JSON object with a field `verdict` that holds the label. The server forces the
JSON structure while decoding, so the only choice the model makes is the token that tells the
label apart, and the probabilities of the labels are those of the tokens that start them. When
the labels differ in their first letter that is the first token of the value; when they share
a start (`V0` to `V3`) it is the first token at which the text written so far names one label,
and the alternatives are read there. Servers report the log-probabilities of the model before
the structure is forced, so tokens that start no label carry mass that must not count; the
labels are normalised among themselves.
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


@dataclass(frozen=True)
class _Position:
    """Where a token sits in the value.

    A token that carries the opening quote has `inside_token` set to what it holds before the
    value starts, which every alternative must start with too; a later token has `value_so_far`
    set to what the value holds before it.
    """

    inside_token: str
    value_so_far: str


def read_label_logprobs[LabelT: StrEnum](
    tokens: Sequence[GeneratedToken], labels: type[LabelT]
) -> LabelReading[LabelT]:
    """The probability of each label, from the alternatives at the token that names the label.

    A token counts for a label when what it adds to the text after the opening quote of the
    value, without closing quote, brace or space, is a non-empty start of that label and of no
    other. The token that names the label is the first one that the generated text makes a start
    of one label only; a token that is still the start of several, such as the `V` of `V2`,
    passes to the next. Probabilities sum to 1.

    Raises:
        VerdictLogprobError: The tokens are empty, hold no verdict field, end before the value
            names a label, or no alternative at the position that names it starts a label.
    """
    text = "".join(token.token for token in tokens)
    match = re.search(VERDICT_VALUE_PATTERN, text)
    if match is None:
        message = "the answer holds no verdict field, or its logprobs were not kept"
        raise VerdictLogprobError(message)
    starts = list(accumulate((len(token.token) for token in tokens), initial=0))
    first = bisect_right(starts, match.end()) - 1
    for index in range(first, len(tokens)):
        position = _position(text, starts[index], match.end())
        generated = _labels_started_by(tokens[index].token, position, labels)
        if len(generated) > 1:
            continue
        return _reading(tokens[index], position, labels, generated)
    message = "the answer ends before the value of the verdict names one label"
    raise VerdictLogprobError(message)


def _position(text: str, token_start: int, value_start: int) -> _Position:
    if token_start < value_start:
        return _Position(inside_token=text[token_start:value_start], value_so_far="")
    return _Position(inside_token="", value_so_far=text[value_start:token_start])


def _reading[LabelT: StrEnum](
    token: GeneratedToken, position: _Position, labels: type[LabelT], generated: list[LabelT]
) -> LabelReading[LabelT]:
    mass = dict.fromkeys(labels, 0.0)
    for alternative, logprob in _candidates(token).items():
        started = _labels_started_by(alternative, position, labels)
        if len(started) == 1:
            mass[started[0]] += math.exp(logprob)
    total = sum(mass.values())
    if total == 0:
        message = "no alternative at the position of the verdict starts a label"
        raise VerdictLogprobError(message)
    return LabelReading(
        probabilities={label: probability / total for label, probability in mass.items()},
        chosen=generated[0] if generated else None,
    )


def _candidates(token: GeneratedToken) -> dict[str, float]:
    best = {token.token: token.logprob}
    for alternative in token.top:
        best[alternative.token] = max(alternative.logprob, best.get(alternative.token, -math.inf))
    return best


def _labels_started_by[LabelT: StrEnum](
    alternative: str, position: _Position, labels: type[LabelT]
) -> list[LabelT]:
    if not alternative.startswith(position.inside_token):
        return []
    added = position.value_so_far + alternative.removeprefix(position.inside_token)
    written = added.rstrip(VERDICT_CLOSING_CHARACTERS)
    return [label for label in labels if written and label.value.startswith(written)]


def require_chosen_label(chosen: object, written: object) -> None:
    """Check that the label the generated token starts is the label the answer spells.

    Raises:
        VerdictLogprobError: They differ, so the logprobs are not those of the answer.
    """
    if chosen is not written:
        message = "the label of the answer is not the one its generated token starts"
        raise VerdictLogprobError(message)
