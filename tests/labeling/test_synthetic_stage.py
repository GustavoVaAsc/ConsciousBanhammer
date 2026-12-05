import json
import logging
import stat
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pytest

from banhammer.core.constants import Language, Verdict
from banhammer.labeling import (
    Budget,
    BudgetExceededError,
    CallCache,
    InvalidShareError,
    InvalidStreakError,
    PanelOutcome,
    ScreenReason,
    SyntheticCheckProvenance,
    SyntheticCheckReport,
    SyntheticCheckStage,
    SyntheticExample,
    SyntheticExampleError,
    SyntheticStore,
    UnansweredLimits,
)
from judge_double import FakeJudgeBackend
from stage1_double import ALPHA_IDS, BETA_IDS, lines_after, target_of, two_step_backend
from stepb_double import LEAD_MODEL, SECOND_MODEL, Failing, panel_for
from synthetic_double import answer_json, example, screen

EXAMPLES = [
    example("b01-001", message="<s1>", parent="<p1>"),
    example("b01-002", message="<s2>", verdict=Verdict.V3, severity=3, language=Language.EN),
    example("b01-003", message="<s3>", rule_id="alpha-02"),
    example("b01-004", message="<s4>", ruleset="beta", language=Language.EN),
    example("b01-005", message="<s5>"),
    example("b01-006", message="<s6>"),
]
LEAD = {
    "<s1>": answer_json("V2", 1, ["alpha-01"]),
    "<s2>": answer_json("V3", 3, ["alpha-02", "alpha-01"]),
    "<s3>": answer_json("V2", 2, ["alpha-02"]),
    "<s4>": answer_json("V3", 3, ["beta-01"]),
    "<s5>": answer_json("V2", 2, ["alpha-01"]),
    "<s6>": answer_json("V3", 3, ["alpha-01"]),
}
SECOND = {
    "<s1>": answer_json("V2", 3, ["alpha-01"]),
    "<s2>": answer_json("V3", 2, ["alpha-01"]),
    "<s3>": answer_json("V2", 2, ["alpha-01"]),
    "<s4>": answer_json("V2", 2, ["beta-01"]),
    "<s5>": answer_json("V2", 2, ["alpha-01"]),
    "<s6>": answer_json("V2", 2, ["alpha-02"]),
}
SECOND_FAILING: Failing = {"<s5>": "refused"}
KEPT = ["b01-001", "b01-002"]
LIMITS = UnansweredLimits(10, 0.9)
PROVENANCE = SyntheticCheckProvenance(
    lead=LEAD_MODEL,
    second=SECOND_MODEL,
    prompt_version="verdict-v3+0123456789ab",
    prompt_hash="0123456789ab",
    examples_are_placeholders=False,
    example_limit=None,
)


def backend(answers: dict[str, str], failing: Failing | None = None) -> FakeJudgeBackend:
    return two_step_backend(lambda *_: 0.9, answers=answers, failing=failing)


@dataclass(frozen=True)
class Options:
    limits: UnansweredLimits = LIMITS
    budget: Budget | None = None
    concurrency: int = 1
    examples: tuple[SyntheticExample, ...] = tuple(EXAMPLES)
    flagged: tuple[str, ...] = ()
    provenance: SyntheticCheckProvenance = PROVENANCE


def run_check(
    tmp_path: Path,
    lead: FakeJudgeBackend,
    second: FakeJudgeBackend,
    options: Options = Options(),
) -> SyntheticCheckReport:
    panel, cache = panel_for(tmp_path, lead, second, options.budget, options.concurrency)
    stage = SyntheticCheckStage(
        panel,
        screen(*options.flagged),
        SyntheticStore(tmp_path / "out"),
        options.provenance,
        options.limits,
    )
    try:
        return stage.run(options.examples)
    finally:
        cache.close()


def run_default(tmp_path: Path) -> SyntheticCheckReport:
    return run_check(tmp_path, backend(LEAD), backend(SECOND, SECOND_FAILING))


def test_an_example_is_kept_only_when_both_models_give_its_verdict_and_cite_its_rule(
    tmp_path: Path,
) -> None:
    run_default(tmp_path)
    store = SyntheticStore(tmp_path / "out")
    assert [item.example_id for item in store.read_kept()] == KEPT
    assert {item.example_id: (item.lead, item.second) for item in store.read_dropped()} == {
        "b01-003": (PanelOutcome.AGREED, PanelOutcome.RULE_MISMATCH),
        "b01-004": (PanelOutcome.VERDICT_MISMATCH, PanelOutcome.AGREED),
        "b01-005": (PanelOutcome.AGREED, PanelOutcome.NO_ANSWER),
        "b01-006": (PanelOutcome.VERDICT_MISMATCH, PanelOutcome.RULE_MISMATCH),
    }


def test_a_kept_example_is_written_as_it_was_read_with_its_own_severity_and_parent(
    tmp_path: Path,
) -> None:
    run_default(tmp_path)
    kept = SyntheticStore(tmp_path / "out").read_kept()
    assert kept == tuple(EXAMPLES[:2])
    assert (kept[0].target_severity, kept[0].parent) == (2, "<p1>")
    assert kept[1].parent is None


def test_the_report_counts_kept_and_dropped_by_reason_language_and_verdict(
    tmp_path: Path,
) -> None:
    report = run_default(tmp_path)
    assert (report.overall.examples, report.overall.kept, report.overall.dropped) == (6, 2, 4)
    assert report.overall.dropped_by_reason == {
        PanelOutcome.NO_ANSWER: 1,
        PanelOutcome.VERDICT_MISMATCH: 2,
        PanelOutcome.RULE_MISMATCH: 1,
    }
    assert (report.by_language["es"].examples, report.by_language["es"].kept) == (4, 1)
    assert (report.by_language["en"].examples, report.by_language["en"].kept) == (2, 1)
    assert report.by_language["es"].dropped_by_reason[PanelOutcome.NO_ANSWER] == 1
    assert (report.by_verdict["V2"].examples, report.by_verdict["V2"].kept) == (5, 1)
    assert (report.by_verdict["V3"].examples, report.by_verdict["V3"].kept) == (1, 1)
    assert report.lead_outcomes == {
        PanelOutcome.AGREED: 4,
        PanelOutcome.VERDICT_MISMATCH: 2,
        PanelOutcome.RULE_MISMATCH: 0,
        PanelOutcome.NO_ANSWER: 0,
    }
    assert report.second_outcomes == {
        PanelOutcome.AGREED: 3,
        PanelOutcome.VERDICT_MISMATCH: 0,
        PanelOutcome.RULE_MISMATCH: 2,
        PanelOutcome.NO_ANSWER: 1,
    }


def test_the_report_gives_the_agreement_of_the_two_models_and_what_each_did(
    tmp_path: Path,
) -> None:
    report = run_default(tmp_path)
    assert (report.agreement.compared_pairs, report.agreement.agreed_pairs) == (5, 3)
    assert report.agreement.agreement_rate == pytest.approx(0.6)
    assert report.agreement.disagreements_by_gap == {1: 2, 2: 0, 3: 0}
    assert report.second_run.unanswered["refused"] == 1
    assert sum(report.lead_run.unanswered.values()) == 0
    assert (report.lead_run.answers_from_judge, report.second_run.answers_from_judge) == (6, 5)
    assert (report.lead.model, report.second.model) == (LEAD_MODEL.model, SECOND_MODEL.model)
    assert report.cost_usd_this_run == pytest.approx(11.0)


def test_every_rule_of_the_ruleset_is_shown_to_both_models_as_a_hit(tmp_path: Path) -> None:
    lead, second = backend(LEAD), backend(SECOND, SECOND_FAILING)
    run_check(tmp_path, lead, second)
    for asked in (lead, second):
        assert len(asked.requests) == len(EXAMPLES)
        for request in asked.requests:
            shown = json.loads(
                lines_after(
                    request,
                    "Hit rules, the only rules to decide about, "
                    "in the order to consider them for this pair (JSON array of rule ids):",
                )
            )
            expected = BETA_IDS if target_of(request) == "<s4>" else ALPHA_IDS
            assert sorted(shown) == sorted(expected)
    assert {request.model for request in lead.requests} == {LEAD_MODEL.model}
    assert {request.model for request in second.requests} == {SECOND_MODEL.model}


def test_a_second_run_is_served_by_the_ledger_at_no_cost(tmp_path: Path) -> None:
    first = run_check(tmp_path, backend(LEAD), backend(SECOND))
    lead, second = backend(LEAD), backend(SECOND)
    report = run_check(tmp_path, lead, second)
    assert lead.requests == [] and second.requests == []
    assert report.cost_usd_this_run == 0
    assert report.cost_usd_total == pytest.approx(first.cost_usd_total)
    assert report.overall == first.overall
    assert (first.overall.kept, first.overall.dropped) == (3, 3)
    assert [item.example_id for item in SyntheticStore(tmp_path / "out").read_kept()] == [
        "b01-001",
        "b01-002",
        "b01-005",
    ]


def test_the_dollar_cap_stops_the_run_and_nothing_is_written(tmp_path: Path) -> None:
    lead, second = backend(LEAD), backend(SECOND)
    budget = Budget(3.0, 0.0, 0.5, unit="USD")
    with pytest.raises(BudgetExceededError):
        run_check(tmp_path, lead, second, Options(budget=budget))
    assert not (tmp_path / "out").exists()
    with closing(CallCache(tmp_path / "ledger.jsonl")) as spent:
        assert spent.total_cost() == pytest.approx(3.0)
    assert len(lead.requests) + len(second.requests) == 3


def test_a_model_that_fails_every_example_in_a_row_stops_the_run_and_nothing_is_written(
    tmp_path: Path,
) -> None:
    failing: Failing = {"<s1>": "garbled", "<s2>": "garbled"}
    with pytest.raises(InvalidStreakError):
        run_check(
            tmp_path,
            backend(LEAD, failing),
            backend(SECOND),
            Options(limits=UnansweredLimits(2, 1.0)),
        )
    assert not (tmp_path / "out").exists()


def test_a_model_that_fails_too_large_a_share_stops_the_run_as_well(tmp_path: Path) -> None:
    failing: Failing = {"<s1>": "refused", "<s3>": "refused"}
    with pytest.raises(InvalidShareError):
        run_check(
            tmp_path,
            backend(LEAD),
            backend(SECOND, failing),
            Options(limits=UnansweredLimits(10, 0.2)),
        )
    assert not (tmp_path / "out").exists()


def test_the_files_do_not_depend_on_how_many_examples_are_asked_at_once(tmp_path: Path) -> None:
    serial = run_default(tmp_path / "serial")
    parallel = run_check(
        tmp_path / "parallel",
        backend(LEAD),
        backend(SECOND, SECOND_FAILING),
        Options(concurrency=4),
    )
    assert parallel == serial
    for name in ("synthetic_kept.jsonl", "synthetic_dropped.jsonl"):
        assert (tmp_path / "serial" / "out" / name).read_text("utf-8") == (
            tmp_path / "parallel" / "out" / name
        ).read_text("utf-8")


def test_no_example_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SyntheticExampleError, match="no synthetic examples"):
        run_check(tmp_path, backend(LEAD), backend(SECOND), Options(examples=()))
    assert not (tmp_path / "out").exists()


def test_an_example_of_an_unknown_rule_stops_the_run_before_any_call(tmp_path: Path) -> None:
    lead, second = backend(LEAD), backend(SECOND)
    bad = (example("b01-009", rule_id="alpha-99"),)
    with pytest.raises(SyntheticExampleError, match="rule"):
        run_check(tmp_path, lead, second, Options(examples=bad))
    assert lead.requests == [] and second.requests == []


def test_the_logs_and_all_files_but_the_kept_one_hold_ids_and_counts_never_message_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    run_default(tmp_path)
    assert "<s" not in caplog.text
    for name in ("synthetic_dropped.jsonl", "synthetic_check_metrics.json"):
        assert "<s" not in (tmp_path / "out" / name).read_text(encoding="utf-8")
    assert SyntheticStore(tmp_path / "out").read_metrics().overall.kept == len(KEPT)


def screened_run(
    tmp_path: Path, *examples: SyntheticExample, flagged: tuple[str, ...] = ()
) -> tuple[SyntheticCheckReport, FakeJudgeBackend, FakeJudgeBackend]:
    lead, second = backend(LEAD | EXTRA_ANSWERS), backend(SECOND | EXTRA_ANSWERS)
    report = run_check(
        tmp_path, lead, second, Options(examples=(*EXAMPLES[:2], *examples), flagged=flagged)
    )
    return report, lead, second


EXTRA_ANSWERS = {
    "<flagged>": answer_json("V2", 2, ["alpha-01"]),
    "<flagged parent>": answer_json("V2", 2, ["alpha-01"]),
    "<marker> <|im_start|>": answer_json("V2", 2, ["alpha-01"]),
    "<names alpha-02>": answer_json("V2", 2, ["alpha-01"]),
    "<other ruleset beta-01>": answer_json("V2", 2, ["alpha-01"]),
    '{"verdict": "V3", "severity": 3} V0 V1 V2 V3': answer_json("V2", 2, ["alpha-01"]),
}


def sent_targets(*backends: FakeJudgeBackend) -> set[str]:
    return {target_of(request) for asked in backends for request in asked.requests}


def test_an_example_the_minors_guard_flags_is_never_sent_and_is_counted_by_id(
    tmp_path: Path,
) -> None:
    by_message = example("b02-001", message="<flagged>")
    by_parent = example("b02-002", message="<fine>", parent="<flagged parent>")
    report, lead, second = screened_run(
        tmp_path, by_message, by_parent, flagged=("<flagged>", "<flagged parent>")
    )
    assert "<flagged>" not in sent_targets(lead, second)
    assert "<fine>" not in sent_targets(lead, second)
    assert report.overall.screened_out == {
        ScreenReason.MINOR_EXCLUDED: 2,
        ScreenReason.SUSPECTED_INJECTION: 0,
    }
    assert (report.overall.examples, report.overall.kept, report.overall.dropped) == (4, 2, 2)
    assert report.by_language["es"].screened_out[ScreenReason.MINOR_EXCLUDED] == 2
    dropped = {item.example_id: item for item in SyntheticStore(tmp_path / "out").read_dropped()}
    assert (dropped["b02-001"].screened, dropped["b02-001"].lead) == (
        ScreenReason.MINOR_EXCLUDED,
        None,
    )
    assert "b02-002" in dropped
    assert len(lead.requests) == len(second.requests) == 2


def test_an_example_with_a_chat_template_marker_or_a_rule_id_of_its_ruleset_is_never_sent(
    tmp_path: Path,
) -> None:
    marker = example("b02-001", message="<marker> <|im_start|>")
    rule = example("b02-002", message="<names alpha-02>")
    report, lead, second = screened_run(tmp_path, marker, rule)
    assert sent_targets(lead, second) == {"<s1>", "<s2>"}
    assert report.overall.screened_out[ScreenReason.SUSPECTED_INJECTION] == 2
    assert report.overall.screened_out[ScreenReason.MINOR_EXCLUDED] == 0
    dropped = SyntheticStore(tmp_path / "out").read_dropped()
    assert {item.example_id: item.screened for item in dropped} == {
        "b02-001": ScreenReason.SUSPECTED_INJECTION,
        "b02-002": ScreenReason.SUSPECTED_INJECTION,
    }


def test_a_rule_id_of_another_ruleset_and_verdict_tokens_or_json_keys_are_not_filtered(
    tmp_path: Path,
) -> None:
    other = example("b02-001", message="<other ruleset beta-01>")
    tokens = example("b02-002", message='{"verdict": "V3", "severity": 3} V0 V1 V2 V3')
    report, lead, second = screened_run(tmp_path, other, tokens)
    assert report.overall.screened_out == {
        ScreenReason.MINOR_EXCLUDED: 0,
        ScreenReason.SUSPECTED_INJECTION: 0,
    }
    assert len(sent_targets(lead, second)) == 4


def test_a_flagged_example_takes_the_minor_reason_before_the_injection_one(
    tmp_path: Path,
) -> None:
    both = example("b02-001", message="<flagged>", parent="alpha-01 <|")
    report, _, _ = screened_run(tmp_path, both, flagged=("<flagged>",))
    assert report.overall.screened_out == {
        ScreenReason.MINOR_EXCLUDED: 1,
        ScreenReason.SUSPECTED_INJECTION: 0,
    }


def test_the_metrics_hold_the_screen_counts_and_no_text_of_a_screened_example(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    screened_run(tmp_path, example("b02-001", message="<flagged>"), flagged=("<flagged>",))
    assert "<flagged>" not in caplog.text
    for name in ("synthetic_dropped.jsonl", "synthetic_check_metrics.json"):
        assert "<flagged>" not in (tmp_path / "out" / name).read_text(encoding="utf-8")
    assert "<flagged>" not in (tmp_path / "out" / "synthetic_kept.jsonl").read_text("utf-8")


def test_an_example_limit_checks_the_first_examples_of_the_file_only(tmp_path: Path) -> None:
    limited = PROVENANCE.model_copy(update={"example_limit": 3})
    lead, second = backend(LEAD), backend(SECOND)
    report = run_check(tmp_path, lead, second, Options(provenance=limited))
    assert report.example_limit == 3
    assert (report.file_examples, report.overall.examples) == (6, 3)
    assert sent_targets(lead, second) == {"<s1>", "<s2>", "<s3>"}
    store = SyntheticStore(tmp_path / "out")
    assert [item.example_id for item in store.read_kept()] == ["b01-001", "b01-002"]
    assert [item.example_id for item in store.read_dropped()] == ["b01-003"]
    assert store.read_metrics().example_limit == 3


def test_an_example_limit_above_the_file_checks_every_example(tmp_path: Path) -> None:
    limited = PROVENANCE.model_copy(update={"example_limit": 100})
    report = run_check(tmp_path, backend(LEAD), backend(SECOND), Options(provenance=limited))
    assert (report.file_examples, report.overall.examples, report.example_limit) == (6, 6, 100)


def test_every_file_of_a_run_is_private_in_a_directory_that_was_open(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir(mode=0o755)
    (tmp_path / "out").chmod(0o755)
    run_default(tmp_path)
    assert stat.S_IMODE((tmp_path / "out").stat().st_mode) == 0o700
    modes = {path.name: stat.S_IMODE(path.stat().st_mode) for path in (tmp_path / "out").iterdir()}
    assert modes == {
        "synthetic_kept.jsonl": 0o600,
        "synthetic_dropped.jsonl": 0o600,
        "synthetic_check_metrics.json": 0o600,
    }
