import pytest

from banhammer.core.constants import Verdict
from banhammer.models.errors import TrainingDataError
from banhammer.models.example_encoder import ExampleEncoder
from banhammer.models.input_builder import InputBuilder
from models_tiny import models_settings, sentence, tiny_tokenizer
from models_training import example, ruleset


def encoder(*, flat: bool = False) -> ExampleEncoder:
    builder = InputBuilder(tiny_tokenizer(), models_settings().layout)
    return ExampleEncoder(builder, {"r1": ruleset("r1", rule_count=3)}, flat=flat)


def test_a_message_has_one_input_per_rule_of_its_ruleset() -> None:
    encoded = encoder().encode(example(rule_ids=("r1-1",)))
    assert len(encoded.with_context.item_ids) == 3


def test_the_labels_mark_the_cited_rules_with_the_severity_of_the_pair() -> None:
    encoded = encoder().encode(
        example(
            verdict=Verdict.V2, severity=3, rule_ids=("r1-0", "r1-2"), inclusion_probability=0.5
        )
    )
    labels = encoded.with_context.labels
    assert labels is not None
    assert labels.violations == (True, False, True)
    assert labels.severities == (3, 0, 3)
    assert labels.verdict is Verdict.V2
    assert labels.weight == 2.0


def test_a_message_without_a_violation_labels_every_rule_clean() -> None:
    labels = encoder().encode(example(verdict=Verdict.V0, severity=0)).with_context.labels
    assert labels is not None
    assert labels.violations == (False, False, False)
    assert labels.severities == (0, 0, 0)


def test_a_parent_makes_the_context_free_input_shorter() -> None:
    encoded = encoder().encode(example(parent=sentence(7, 8, 9)))
    with_context = encoded.with_context.item_ids
    without_context = encoded.without_context.item_ids
    assert all(len(a) > len(b) for a, b in zip(with_context, without_context, strict=True))


def test_a_message_without_a_parent_has_one_input_either_way() -> None:
    encoded = encoder().encode(example(parent=None))
    assert encoded.with_context is encoded.without_context


def test_the_flat_baseline_gets_one_input_with_the_primary_severity() -> None:
    encoded = encoder(flat=True).encode(example(verdict=Verdict.V2, severity=3, rule_ids=("r1-1",)))
    assert len(encoded.with_context.item_ids) == 1
    assert encoded.with_context.labels is not None
    assert encoded.with_context.labels.severities == (3,)
    assert encoded.with_context.labels.violations == (True,)
    assert encoded.with_context is encoded.without_context


def test_an_unknown_ruleset_is_a_training_data_error() -> None:
    with pytest.raises(TrainingDataError, match="ruleset"):
        encoder().encode(example(ruleset_id="other", rule_ids=("other-0",)))


def test_an_unknown_ruleset_id_in_the_error_is_clipped() -> None:
    huge = "r" * 5000
    with pytest.raises(TrainingDataError) as caught:
        encoder().encode(example(ruleset_id=huge, rule_ids=("r1-0",)))
    assert huge not in str(caught.value)
    assert len(str(caught.value)) < 300
