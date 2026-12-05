"""Turns the parts of one row into a `TrainingExample`, with the attributes of its ruleset."""

from collections.abc import Iterable
from dataclasses import dataclass

from pydantic import ValidationError

from banhammer.core.constants import Language, Verdict
from banhammer.models import EvaluationAttributes, ExampleRole, MessageText, TrainingExample
from banhammer.training_data.constants import LabelOrigin
from banhammer.training_data.errors import TrainingDataBuildError
from banhammer.training_data.ruleset_catalog import RulesetCatalog


@dataclass(frozen=True)
class ExampleDraft:
    """The parts of one training row, before the checks of `TrainingExample`."""

    pair_id: str
    ruleset_id: str
    language: Language
    fold: int
    role: ExampleRole
    ruleset_heldout: bool
    message: MessageText
    channel_id: str
    verdict: Verdict
    severity: int
    rule_ids: tuple[str, ...]
    inclusion_probability: float
    source: str
    label_origin: LabelOrigin


@dataclass(frozen=True)
class SourcedExample:
    """A training row, the stratum its pair was sampled from and who gave its label."""

    example: TrainingExample
    source: str
    label_origin: LabelOrigin


class ExampleFactory:
    """Builds `TrainingExample` from a draft, filling the platform and the rule type (D42)."""

    def __init__(self, catalog: RulesetCatalog) -> None:
        """Take the catalog that knows the platform of each ruleset and the type of each rule."""
        self._catalog = catalog

    def make_all(self, drafts: Iterable[ExampleDraft]) -> list[SourcedExample]:
        """The examples of `drafts`, in order.

        Raises:
            TrainingDataBuildError: Some drafts are not valid examples; the count and the first
                reason are given, never a message text.
        """
        examples: list[SourcedExample] = []
        reasons: list[str] = []
        for draft in drafts:
            try:
                examples.append(
                    SourcedExample(self._example(draft), draft.source, draft.label_origin)
                )
            except ValidationError as error:
                reasons.append(error.errors(include_input=False, include_url=False)[0]["msg"])
        if reasons:
            message = f"{len(reasons)} row(s) are not valid training examples; first: {reasons[0]}"
            raise TrainingDataBuildError(message)
        return examples

    def _example(self, draft: ExampleDraft) -> TrainingExample:
        primary = draft.rule_ids[0] if draft.rule_ids else None
        return TrainingExample(
            pair_id=draft.pair_id,
            ruleset_id=draft.ruleset_id,
            fold=draft.fold,
            role=draft.role,
            ruleset_heldout=draft.ruleset_heldout,
            message=draft.message,
            verdict=draft.verdict,
            severity=draft.severity,
            rule_ids=draft.rule_ids,
            inclusion_probability=draft.inclusion_probability,
            attributes=EvaluationAttributes(
                channel_id=draft.channel_id,
                language=draft.language,
                platform=self._catalog.platform(draft.ruleset_id),
                rule_type=(
                    None if primary is None else self._catalog.rule_type(draft.ruleset_id, primary)
                ),
            ),
        )
