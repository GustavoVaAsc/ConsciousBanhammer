import datetime
import json
from pathlib import Path
from typing import Literal

import polars as pl
import pytest

from banhammer.core.constants import Verdict
from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling import (
    BakeoffScorer,
    Budget,
    BudgetExceededError,
    CallCache,
    DevSource,
    DevStratum,
    HitBakeoffInputError,
    HitBakeoffProvenance,
    HitBakeoffReport,
    HitBakeoffStage,
    HitBakeoffStore,
    HitDetector,
    HitVariant,
    InvalidStreakError,
    JudgeBackend,
    JudgeClient,
    JudgeCompletion,
    JudgeRequest,
    UnansweredLimits,
    unique_pairs,
    with_message_text,
)
from judge_double import MODEL, REVISION, FakeJudgeBackend, labeling_settings
from stage1_double import (
    EvidenceBackend,
    is_hit_request,
    messages_frame,
    pairs_frame,
    stage1_prompt,
    target_of,
    two_step_backend,
)

THRESHOLDS = [0.5, 0.9]
MESSAGES = {f"m{n}": f"<text {n}>" for n in range(1, 7)}
PAIR_IDS = [f"alpha|m{n}" for n in range(1, 7)]
HALVES = {
    "alpha|m1": DevSource.UNIFORM,
    "alpha|m2": DevSource.UNIFORM,
    "alpha|m3": DevSource.UNIFORM,
    "alpha|m4": DevSource.HIT,
    "alpha|m5": DevSource.HIT,
    "alpha|m6": DevSource.HIT,
}
P_YES = {
    "<text 1>": 0.99,
    "<text 2>": 0.2,
    "<text 3>": 0.95,
    "<text 4>": 0.7,
    "<text 5>": 0.1,
    "<text 6>": 0.6,
}
RULES = 3


def label(pair_id: str, verdict: Verdict, *, skipped: bool = False) -> HumanVerdictLabel:
    violation = verdict is not Verdict.V0
    return HumanVerdictLabel(
        pair_id=pair_id,
        verdict=None if skipped else verdict,
        severity=None if skipped else (1 if violation else 0),
        rule_ids=("alpha-01",) if violation and not skipped else (),
        discretion_used=False,
        skipped=skipped,
        labelled_at=datetime.datetime(2026, 12, 4, tzinfo=datetime.UTC),
        annotator="owner",
    )


LABELS = {
    "alpha|m1": label("alpha|m1", Verdict.V0),
    "alpha|m2": label("alpha|m2", Verdict.V0),
    "alpha|m3": label("alpha|m3", Verdict.V1),
    "alpha|m4": label("alpha|m4", Verdict.V0),
    "alpha|m5": label("alpha|m5", Verdict.V1),
    "alpha|m6": label("alpha|m6", Verdict.V1),
}
DRAW = [DevStratum(pair_id=pair_id, source=HALVES[pair_id]) for pair_id in PAIR_IDS]


def items() -> pl.DataFrame:
    pairs = pairs_frame([{"pair_id": pair_id, "fold": 1} for pair_id in PAIR_IDS])
    return with_message_text(unique_pairs(pairs), messages_frame(MESSAGES))


def stage_for(
    tmp_path: Path,
    backend: JudgeBackend,
    variant: HitVariant = HitVariant.PLAIN,
    *,
    limit: int = 1000,
    limits: UnansweredLimits | None = None,
) -> HitBakeoffStage:
    settings = labeling_settings(tmp_path, max_calls=limit)
    cache = CallCache(settings.cache_dir / "bakeoff_calls.jsonl")
    prompt = stage1_prompt(variant=variant)
    client = JudgeClient(
        backend,
        cache,
        Budget(limit, cache.cost_of(MODEL, REVISION, prompt.prompt_version)),
        settings,
    )
    return HitBakeoffStage(
        HitDetector(client, prompt.hit, 1),
        BakeoffScorer(THRESHOLDS),
        HitBakeoffStore(tmp_path / "reports"),
        HitBakeoffProvenance(
            model=MODEL,
            revision=REVISION,
            hit_variant=variant,
            prompt_version=prompt.prompt_version,
            prompt_hash=prompt.prompt_hash,
            examples_are_placeholders=False,
        ),
        limits or UnansweredLimits(max_consecutive=10, max_share=0.5),
    )


def backend_of(*refused: str, truncated: tuple[str, ...] = ()) -> FakeJudgeBackend:
    failing: dict[str, Literal["refused", "truncated"]] = {
        **dict.fromkeys(refused, "refused"),
        **dict.fromkeys(truncated, "truncated"),
    }
    return two_step_backend(lambda target, _rule: P_YES[target], failing=failing)


def run(
    stage: HitBakeoffStage, labels: dict[str, HumanVerdictLabel] | None = None
) -> HitBakeoffReport:
    return stage.run(items(), DRAW, LABELS if labels is None else labels)


def test_the_stage_scores_each_threshold_overall_and_per_half(tmp_path: Path) -> None:
    report = run(stage_for(tmp_path, backend_of()))
    assert (report.draw_pairs, report.scored_pairs, report.violation_pairs) == (6, 6, 3)
    at_half = {score.threshold: score for score in report.overall.thresholds}[0.5]
    assert (at_half.true_positives, at_half.false_positives, at_half.false_negatives) == (2, 2, 1)
    assert at_half.precision == pytest.approx(0.5)
    assert at_half.recall == pytest.approx(2 / 3)
    at_nine = {score.threshold: score for score in report.overall.thresholds}[0.9]
    assert (at_nine.true_positives, at_nine.false_positives, at_nine.false_negatives) == (1, 1, 2)
    uniform = {s.threshold: s for s in report.by_half[DevSource.UNIFORM].thresholds}[0.5]
    assert (uniform.true_positives, uniform.false_positives) == (1, 1)
    hit = {s.threshold: s for s in report.by_half[DevSource.HIT].thresholds}[0.5]
    assert (hit.true_positives, hit.false_positives, hit.false_negatives) == (1, 1, 1)


def test_the_false_positive_hits_name_pair_rule_and_p_yes_of_clean_pairs(tmp_path: Path) -> None:
    report = run(stage_for(tmp_path, backend_of()))
    hits = [(hit.pair_id, hit.p_yes) for hit in report.false_positive_hits]
    assert hits[0] == ("alpha|m1", pytest.approx(0.99))
    assert {pair_id for pair_id, _ in hits} == {"alpha|m1", "alpha|m4"}
    assert len(hits) == 2 * RULES


def test_only_the_hit_step_is_asked_and_no_stage1_labels_are_written(tmp_path: Path) -> None:
    backend = backend_of()
    run(stage_for(tmp_path, backend))
    assert len(backend.requests) == len(PAIR_IDS) * RULES
    assert all(is_hit_request(request) for request in backend.requests)
    assert list(tmp_path.rglob("stage1_*")) == []


def test_the_report_is_written_under_the_variant_and_the_model_and_holds_no_message_text(
    tmp_path: Path,
) -> None:
    report_hash = run(stage_for(tmp_path, backend_of())).prompt_hash
    written = list((tmp_path / "reports").iterdir())
    assert [path.name for path in written] == [
        f"hit_bakeoff_plain_Qwen-Qwen2.5-7B-Instruct-AWQ_{report_hash}.json"
    ]
    text = written[0].read_text(encoding="utf-8")
    assert "<text" not in text
    report = json.loads(text)
    assert report["hit_variant"] == "plain"
    assert report["model"] == MODEL
    assert report["revision"] == REVISION
    assert report["thresholds"] == THRESHOLDS
    assert report["prompt_version"].startswith("verdict-v3+")
    assert set(report["by_half"]) == {"uniform", "hit"}


def test_the_evidence_variant_writes_its_own_report_and_calls_under_its_own_version(
    tmp_path: Path,
) -> None:
    plain = run(stage_for(tmp_path, backend_of()))
    evidence = EvidenceBackend(backend_of(), lambda _target, _rule: "words")
    report = run(stage_for(tmp_path, evidence, HitVariant.EVIDENCE))
    assert report.hit_variant is HitVariant.EVIDENCE
    assert report.prompt_hash != plain.prompt_hash
    assert len(evidence.requests) == len(PAIR_IDS) * RULES
    assert sorted(path.name for path in (tmp_path / "reports").iterdir()) == sorted(
        [
            f"hit_bakeoff_evidence_Qwen-Qwen2.5-7B-Instruct-AWQ_{report.prompt_hash}.json",
            f"hit_bakeoff_plain_Qwen-Qwen2.5-7B-Instruct-AWQ_{plain.prompt_hash}.json",
        ]
    )


def test_a_skipped_pair_and_a_pair_without_a_record_are_left_out_and_counted(
    tmp_path: Path,
) -> None:
    labels = {pair_id: record for pair_id, record in LABELS.items() if pair_id != "alpha|m5"}
    labels["alpha|m2"] = label("alpha|m2", Verdict.V0, skipped=True)
    backend = backend_of()
    report = run(stage_for(tmp_path, backend), labels)
    assert (report.draw_pairs, report.scored_pairs) == (6, 4)
    assert (report.skipped_pairs, report.unlabelled_pairs) == (1, 1)
    assert len(backend.requests) == 4 * RULES


def test_a_label_of_a_pair_outside_the_draw_is_ignored(tmp_path: Path) -> None:
    labels = LABELS | {"alpha|m9": label("alpha|m9", Verdict.V1)}
    backend = backend_of()
    report = run(stage_for(tmp_path, backend), labels)
    assert report.scored_pairs == 6
    assert len(backend.requests) == 6 * RULES


def test_a_pair_the_judge_refuses_is_counted_and_left_out_of_the_scores(tmp_path: Path) -> None:
    report = run(stage_for(tmp_path, backend_of("<text 6>")))
    assert report.scored_pairs == 5
    assert report.overall.pairs == 5
    assert (report.unanswered.failed, report.unanswered.truncated) == (1, 0)
    assert report.unanswered.logprob_error == 0


def test_a_truncated_pair_is_counted_apart_from_a_refused_one_and_is_not_asked_again(
    tmp_path: Path,
) -> None:
    backend = backend_of("<text 6>", truncated=("<text 5>",))
    report = run(stage_for(tmp_path, backend))
    assert (report.unanswered.failed, report.unanswered.truncated) == (1, 1)
    assert report.scored_pairs == 4
    asked_about_5 = [r for r in backend.requests if target_of(r) == "<text 5>"]
    assert len(asked_about_5) <= RULES


class WithoutLogprobs:
    """A backend that answers every call about `targets` with no logprobs."""

    def __init__(self, inner: FakeJudgeBackend, targets: set[str]) -> None:
        self._inner = inner
        self._targets = targets

    def ensure_ready(self) -> None:
        self._inner.ensure_ready()

    def close(self) -> None:
        self._inner.close()

    def complete(self, request: JudgeRequest) -> JudgeCompletion:
        completion = self._inner.complete(request)
        if target_of(request) in self._targets:
            return completion.model_copy(update={"token_logprobs": ()})
        return completion


def test_a_pair_whose_logprobs_do_not_read_is_counted_apart_from_a_failed_one(
    tmp_path: Path,
) -> None:
    inner = backend_of("<text 6>")
    stage = stage_for(tmp_path, WithoutLogprobs(inner, {"<text 5>"}))
    report = run(stage)
    assert (report.unanswered.failed, report.unanswered.logprob_error) == (1, 1)
    assert report.unanswered.truncated == 0
    assert report.scored_pairs == 4


def test_unanswered_pairs_are_counted_by_the_owners_verdict_and_by_half(tmp_path: Path) -> None:
    report = run(stage_for(tmp_path, backend_of("<text 3>", "<text 4>", truncated=("<text 5>",))))
    unanswered = report.unanswered
    assert (unanswered.violations, unanswered.clean) == (2, 1)
    assert unanswered.by_half == {DevSource.UNIFORM: 1, DevSource.HIT: 2}
    assert report.scored_pairs + unanswered.violations + unanswered.clean == 6


def test_too_many_refused_pairs_in_a_row_stop_the_run_and_write_nothing(tmp_path: Path) -> None:
    stage = stage_for(
        tmp_path,
        backend_of("<text 1>", "<text 2>"),
        limits=UnansweredLimits(max_consecutive=2, max_share=1.0),
    )
    with pytest.raises(InvalidStreakError):
        run(stage)
    assert not (tmp_path / "reports").exists()


def test_a_warm_cache_makes_no_call_and_gives_the_same_report(tmp_path: Path) -> None:
    first_backend = backend_of()
    first = run(stage_for(tmp_path, first_backend))
    second_backend = backend_of()
    second = run(stage_for(tmp_path, second_backend))
    assert second_backend.requests == []
    assert second.calls_this_run == 0
    assert first.calls_this_run == len(PAIR_IDS) * RULES
    assert second.overall == first.overall
    assert second.false_positive_hits == first.false_positive_hits


def test_the_budget_of_the_bakeoff_stops_the_run(tmp_path: Path) -> None:
    with pytest.raises(BudgetExceededError):
        run(stage_for(tmp_path, backend_of(), limit=5))
    assert not (tmp_path / "reports").exists()


def test_a_draw_pair_that_is_not_among_the_pairs_is_refused_with_a_count(tmp_path: Path) -> None:
    draw = [*DRAW, DevStratum(pair_id="alpha|m9", source=DevSource.HIT)]
    labels = LABELS | {"alpha|m9": label("alpha|m9", Verdict.V1)}
    with pytest.raises(HitBakeoffInputError, match="1 pair\\(s\\) of the dev draw"):
        stage_for(tmp_path, backend_of()).run(items(), draw, labels)


def test_a_draw_with_no_labelled_pair_is_refused(tmp_path: Path) -> None:
    with pytest.raises(HitBakeoffInputError, match="no pair of the dev draw"):
        stage_for(tmp_path, backend_of()).run(items(), DRAW, {})
