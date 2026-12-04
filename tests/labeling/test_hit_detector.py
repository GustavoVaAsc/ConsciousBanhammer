from collections.abc import Callable
from pathlib import Path

import pytest

from banhammer.labeling import (
    Budget,
    CallCache,
    GeneratedToken,
    HitDetector,
    HitVariant,
    JudgeAttemptsExhaustedError,
    JudgeClient,
    JudgeCompletion,
    JudgeRejectedError,
    JudgeRequest,
    VerdictItem,
    VerdictLogprobError,
)
from judge_double import MODEL, REVISION, FakeJudgeBackend, generated_token, labeling_settings
from stage1_double import ALPHA_IDS, EvidenceBackend, stage1_prompt, two_step_backend

ITEM = VerdictItem(pair_id="alpha|m1", ruleset_id="alpha", parent="<parent>", message="<t1>")
PROBABILITIES = {"alpha-01": 0.1, "alpha-02": 0.9, "alpha-03": 0.5}


def detector_for(
    tmp_path: Path,
    backend: FakeJudgeBackend | EvidenceBackend,
    variant: HitVariant = HitVariant.PLAIN,
    *,
    concurrency: int = 2,
    limit: int = 100,
) -> HitDetector:
    settings = labeling_settings(tmp_path, max_calls=limit)
    cache = CallCache(settings.cache_dir / "calls.jsonl")
    prompt = stage1_prompt(variant=variant)
    budget = Budget(limit, cache.cost_of(MODEL, REVISION, prompt.prompt_version))
    return HitDetector(JudgeClient(backend, cache, budget, settings), prompt.hit, concurrency)


def test_the_scan_has_the_p_yes_of_every_rule_of_the_ruleset_in_its_order(tmp_path: Path) -> None:
    backend = two_step_backend(lambda _target, rule: PROBABILITIES[rule])
    scan = detector_for(tmp_path, backend).detect(ITEM)
    assert [(r.rule_id, round(r.p_yes, 6)) for r in scan.readings] == list(PROBABILITIES.items())
    assert scan.from_cache is False
    assert len(backend.requests) == len(ALPHA_IDS)


def test_a_second_scan_of_the_same_pair_is_served_by_the_cache(tmp_path: Path) -> None:
    backend = two_step_backend(lambda _target, rule: PROBABILITIES[rule])
    detector = detector_for(tmp_path, backend)
    first = detector.detect(ITEM)
    again = detector.detect(ITEM)
    assert again.from_cache is True
    assert again.readings == first.readings
    assert len(backend.requests) == len(ALPHA_IDS)


def test_the_evidence_variant_reads_the_same_p_yes_after_a_quote(tmp_path: Path) -> None:
    backend = EvidenceBackend(
        two_step_backend(lambda _target, rule: PROBABILITIES[rule]),
        lambda _target, _rule: "some words",
    )
    scan = detector_for(tmp_path, backend, HitVariant.EVIDENCE).detect(ITEM)
    assert [round(r.p_yes, 6) for r in scan.readings] == list(PROBABILITIES.values())


def test_a_refused_call_leaves_the_pair_unscanned_and_raises_the_refusal(tmp_path: Path) -> None:
    backend = two_step_backend(lambda _target, _rule: 0.1, failing={"<t1>": "refused"})
    with pytest.raises(JudgeRejectedError):
        detector_for(tmp_path, backend).detect(ITEM)


def test_an_answer_outside_the_schema_exhausts_the_attempts(tmp_path: Path) -> None:
    backend = two_step_backend(lambda _target, _rule: 0.1, failing={"<t1>": "garbled"})
    with pytest.raises(JudgeAttemptsExhaustedError):
        detector_for(tmp_path, backend, concurrency=1).detect(ITEM)


class TamperedEvidenceBackend(EvidenceBackend):
    """An evidence backend whose reply tokens are rewritten by `tamper` after the quote."""

    def __init__(
        self,
        inner: FakeJudgeBackend,
        tamper: Callable[[tuple[GeneratedToken, ...]], tuple[GeneratedToken, ...]],
    ) -> None:
        super().__init__(inner, lambda _target, _rule: "some words")
        self._tamper = tamper

    def complete(self, request: JudgeRequest) -> JudgeCompletion:
        completion = super().complete(request)
        return completion.model_copy(
            update={"token_logprobs": self._tamper(completion.token_logprobs)}
        )


def split_the_verdict_token(tokens: tuple[GeneratedToken, ...]) -> tuple[GeneratedToken, ...]:
    label = next(index for index, token in enumerate(tokens) if token.token in {"yes", "no"})
    whole = tokens[label]
    alternatives = tuple((alternative.token[:1], alternative.logprob) for alternative in whole.top)
    return (
        *tokens[:label],
        generated_token(whole.token[:1], whole.logprob, alternatives),
        generated_token(whole.token[1:]),
        *tokens[label + 1 :],
    )


def test_a_verdict_token_split_after_the_quote_is_read_at_its_first_piece(tmp_path: Path) -> None:
    backend = TamperedEvidenceBackend(
        two_step_backend(lambda _target, rule: PROBABILITIES[rule]), split_the_verdict_token
    )
    scan = detector_for(tmp_path, backend, HitVariant.EVIDENCE, concurrency=1).detect(ITEM)
    assert [round(r.p_yes, 6) for r in scan.readings] == list(PROBABILITIES.values())


def test_an_evidence_answer_without_logprobs_is_an_unusable_reading(tmp_path: Path) -> None:
    backend = TamperedEvidenceBackend(
        two_step_backend(lambda _target, rule: PROBABILITIES[rule]), lambda _tokens: ()
    )
    with pytest.raises(VerdictLogprobError):
        detector_for(tmp_path, backend, HitVariant.EVIDENCE, concurrency=1).detect(ITEM)
