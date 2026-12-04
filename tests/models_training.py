from banhammer.core.constants import Language, Verdict
from banhammer.models.batching import ModelBatch, PaddingCollator
from banhammer.models.constants import ExampleRole
from banhammer.models.example_encoder import ExampleEncoder
from banhammer.models.input_builder import InputBuilder
from banhammer.models.records import EncodedMessage, MessageText, RuleItem
from banhammer.models.training_records import (
    EvaluationAttributes,
    RuleEntry,
    RulesetDefinition,
    TrainingExample,
)
from models_tiny import PAD_ID, models_settings, sentence, tiny_tokenizer


def ruleset(ruleset_id: str = "r1", rule_count: int = 3) -> RulesetDefinition:
    return RulesetDefinition(
        ruleset_id=ruleset_id,
        rules=tuple(
            RuleEntry(rule_id=f"{ruleset_id}-{index}", item=RuleItem(text=sentence(index + 1)))
            for index in range(rule_count)
        ),
    )


def attributes(channel_id: str = "c1") -> EvaluationAttributes:
    return EvaluationAttributes(channel_id=channel_id, language=Language.EN, platform="discord")


def example(  # noqa: PLR0913
    pair_id: str = "r1-m1",
    ruleset_id: str = "r1",
    fold: int = 1,
    role: ExampleRole = ExampleRole.TRAIN,
    channel_id: str = "c1",
    *,
    verdict: Verdict = Verdict.V1,
    severity: int = 1,
    rule_ids: tuple[str, ...] | None = None,
    ruleset_heldout: bool = False,
    inclusion_probability: float = 1.0,
    parent: str | None = None,
    words: tuple[int, ...] = (5, 6),
) -> TrainingExample:
    cited = (
        rule_ids
        if rule_ids is not None
        else (() if verdict is Verdict.V0 else (f"{ruleset_id}-0",))
    )
    return TrainingExample(
        pair_id=pair_id,
        ruleset_id=ruleset_id,
        fold=fold,
        role=role,
        ruleset_heldout=ruleset_heldout,
        message=MessageText(text=sentence(*words), parent=parent),
        verdict=verdict,
        severity=severity,
        rule_ids=cited,
        inclusion_probability=inclusion_probability,
        attributes=attributes(channel_id),
    )


def encoded_messages(*, flat: bool = False) -> list[EncodedMessage]:
    encoder = ExampleEncoder(
        InputBuilder(tiny_tokenizer(), models_settings().layout),
        {"r1": ruleset("r1", rule_count=3)},
        flat=flat,
    )
    examples = [
        example("r1-a", verdict=Verdict.V1, severity=1, rule_ids=("r1-0",), parent=sentence(7, 8)),
        example("r1-b", verdict=Verdict.V0, severity=0),
        example("r1-c", verdict=Verdict.V2, severity=2, rule_ids=("r1-0", "r1-1")),
        example("r1-d", verdict=Verdict.V3, severity=3, rule_ids=("r1-2",), parent=sentence(9)),
    ]
    return [encoder.encode(item).with_context for item in examples]


def labelled_batch(*, flat: bool = False) -> ModelBatch:
    return PaddingCollator(PAD_ID).collate(encoded_messages(flat=flat))
