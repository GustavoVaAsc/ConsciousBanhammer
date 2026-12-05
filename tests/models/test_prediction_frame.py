import polars as pl
import pytest
import torch

from banhammer.core.constants import Verdict
from banhammer.evaluation import Column, parse_frame, pool_folds
from banhammer.models.constants import ExampleRole, PredictionColumn
from banhammer.models.errors import TrainingDataError
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.prediction_frame import PredictionFrameBuilder
from banhammer.models.scoring import CollectedScores
from models_training import example, ruleset

RULESETS = {"r1": ruleset("r1", rule_count=3)}


def logits_for(verdicts: list[int]) -> torch.Tensor:
    rows = torch.full((len(verdicts), 4), -6.0)
    for row, verdict in enumerate(verdicts):
        rows[row, verdict] = 6.0
    return rows


def severities_for(severities: list[int]) -> torch.Tensor:
    rows = torch.full((len(severities), 4), -6.0)
    for row, severity in enumerate(severities):
        rows[row, severity] = -0.01
    return torch.log_softmax(rows, dim=1)


def three_rows() -> tuple[list, CollectedScores]:
    examples = [
        example("a", role=ExampleRole.TEST, ruleset_heldout=True, channel_id="c1"),
        example("b", verdict=Verdict.V0, severity=0, role=ExampleRole.TEST, channel_id="c2"),
        example(
            "c",
            verdict=Verdict.V2,
            severity=2,
            rule_ids=("r1-1", "r1-2"),
            role=ExampleRole.TEST,
            channel_id="c3",
            parent="w1",
        ),
    ]
    scores = CollectedScores(
        verdict_logits=logits_for([1, 0, 2]),
        severity_log_probabilities=severities_for([1, 0, 2]),
        citation_slots=torch.tensor([2, 1, 1]),
    )
    return examples, scores


def build(temperature: float = 1.0) -> pl.DataFrame:
    examples, scores = three_rows()
    return (
        PredictionFrameBuilder(JointDecoder()).build(examples, scores, temperature, RULESETS).frame
    )


def test_the_columns_are_those_evaluation_reads_in_the_same_order() -> None:
    assert [item.value for item in PredictionColumn] == [item.value for item in Column]
    assert build().columns == [item.value for item in PredictionColumn]


def test_evaluation_accepts_the_frame() -> None:
    data = parse_frame(build())
    assert data.size == 3
    assert data.inputs.pred_verdict.tolist() == [1, 0, 2]
    assert data.inputs.true_verdict.tolist() == [1, 0, 2]


def test_the_gold_columns_come_from_the_examples() -> None:
    frame = build()
    assert frame["pair_id"].to_list() == ["a", "b", "c"]
    assert frame["gold_verdict"].to_list() == ["V1", "V0", "V2"]
    assert frame["gold_severity"].to_list() == [1, 0, 2]
    assert frame["gold_rule"].to_list() == ["r1-0", None, "r1-1"]
    assert frame["channel_id"].to_list() == ["c1", "c2", "c3"]
    assert frame["ruleset_id"].to_list() == ["r1", "r1", "r1"]


def test_the_prediction_columns_come_from_the_scores() -> None:
    frame = build()
    assert frame["pred_verdict"].to_list() == ["V1", "V0", "V2"]
    assert frame["pred_severity"].to_list() == [1, 0, 2]
    assert frame["pred_rule"].to_list() == ["r1-2", None, "r1-1"]


def test_the_split_follows_the_held_out_flag_and_the_context_the_parent() -> None:
    frame = build()
    assert frame["split"].to_list() == ["held_out", "seen", "seen"]
    assert frame["context_source"].to_list() == ["none", "none", "reply_link"]
    assert frame["language"].to_list() == ["en", "en", "en"]
    assert frame["platform"].to_list() == ["discord"] * 3


def test_the_probabilities_are_a_distribution_whose_top_is_the_prediction() -> None:
    frame = build()
    matrix = frame.select(pl.col([item.value for item in Column if item.value.startswith("prob")]))
    assert matrix.sum_horizontal().to_list() == pytest.approx([1.0, 1.0, 1.0], abs=1e-12)
    top = matrix.to_numpy().argmax(axis=1).tolist()
    assert top == [1, 0, 2]


def test_a_higher_temperature_flattens_the_probabilities() -> None:
    cold = build(temperature=1.0)["probability_v1"][0]
    hot = build(temperature=4.0)["probability_v1"][0]
    assert hot < cold


def test_the_temperature_flattens_a_confident_severity_head_too() -> None:
    examples = [example("a", role=ExampleRole.TEST)]
    verdict = torch.zeros(1, 4)
    severity = torch.log(torch.tensor([[0.001, 0.001, 0.001, 0.997]]))
    scores = CollectedScores(verdict, severity, torch.tensor([0]))
    builder = PredictionFrameBuilder(JointDecoder())
    cold = builder.build(examples, scores, 1.0, RULESETS).frame["probability_v0"][0]
    hot = builder.build(examples, scores, 8.0, RULESETS).frame["probability_v0"][0]
    assert cold < 0.01
    assert hot > 0.1


def test_a_decoded_verdict_that_the_verdict_head_would_not_pick_is_still_accepted() -> None:
    examples = [example("a", role=ExampleRole.TEST)]
    verdict = torch.log(torch.tensor([[0.10, 0.45, 0.40, 0.05]]))
    severity = torch.log(torch.tensor([[0.001, 0.05, 0.05, 0.899]]))
    scores = CollectedScores(verdict, severity, torch.tensor([0]))
    frame = PredictionFrameBuilder(JointDecoder()).build(examples, scores, 1.0, RULESETS).frame
    assert frame["pred_verdict"].to_list() == ["V2"]
    assert frame["pred_severity"].to_list() == [3]
    parse_frame(frame)


def test_the_flat_baseline_cites_no_rule() -> None:
    examples, scores = three_rows()
    flat = CollectedScores(scores.verdict_logits, scores.severity_log_probabilities, None)
    frame = PredictionFrameBuilder(JointDecoder()).build(examples, flat, 1.0, RULESETS).frame
    assert frame["pred_rule"].to_list() == [None, None, None]
    parse_frame(frame)


def test_the_off_grid_share_is_reported() -> None:
    examples = [example("a", role=ExampleRole.TEST), example("b", role=ExampleRole.TEST)]
    scores = CollectedScores(logits_for([0, 1]), severities_for([3, 1]), torch.tensor([0, 0]))
    result = PredictionFrameBuilder(JointDecoder()).build(examples, scores, 1.0, RULESETS)
    assert result.off_grid_share == pytest.approx(0.5)


def test_frames_of_two_folds_pool_into_one_evaluation_frame() -> None:
    first = build()
    second = first.with_columns(pl.col("pair_id") + "-other")
    pooled = pool_folds({1: first, 2: second})
    assert pooled.height == 6
    parse_frame(pooled)


def test_scores_and_examples_must_have_the_same_length() -> None:
    examples, scores = three_rows()
    with pytest.raises(TrainingDataError, match="2 examples but 3 scores"):
        PredictionFrameBuilder(JointDecoder()).build(examples[:2], scores, 1.0, RULESETS)


def test_an_empty_test_set_is_refused() -> None:
    empty = CollectedScores(torch.empty(0, 4), torch.empty(0, 4), None)
    with pytest.raises(TrainingDataError, match="no test"):
        PredictionFrameBuilder(JointDecoder()).build([], empty, 1.0, RULESETS)


def test_a_frame_built_from_a_decision_has_the_same_columns_and_parses() -> None:
    examples, scores = three_rows()
    decoder = JointDecoder()
    decision = decoder.decode(
        torch.log_softmax(scores.verdict_logits, dim=-1), scores.severity_log_probabilities
    )
    builder = PredictionFrameBuilder(decoder)
    from_scores = builder.build(examples, scores, 1.0, RULESETS).frame
    cited = from_scores["pred_rule"].to_list()
    from_decision = builder.from_decision(examples, decision, cited).frame
    assert from_decision.equals(from_scores)
    assert parse_frame(from_decision).size == 3


def test_a_decision_and_its_rules_must_be_one_per_example() -> None:
    examples, scores = three_rows()
    decoder = JointDecoder()
    decision = decoder.decode(
        torch.log_softmax(scores.verdict_logits, dim=-1), scores.severity_log_probabilities
    )
    with pytest.raises(TrainingDataError):
        PredictionFrameBuilder(decoder).from_decision(examples, decision, [None])
    with pytest.raises(TrainingDataError):
        PredictionFrameBuilder(decoder).from_decision([], decision, [])
