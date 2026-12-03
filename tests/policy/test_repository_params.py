from datetime import timedelta
from pathlib import Path

import pytest

from banhammer.core.constants import PARAMS_FILE_NAME, SanctionKind, Verdict
from banhammer.core.settings import ParamsFile
from banhammer.policy import POLICY_SECTION, Action, PolicyEngine, PolicySettings
from banhammer.rules import RuleCorpus, RuleCorpusLoader
from policy_builders import D7_GRID, D40_CRISIS_RULE_IDS, case

HIJOS_DE_FHS = "hijos-de-fhs"
LADDER_CELLS = [
    (SanctionKind.CONTENT_ACTION, None),
    (SanctionKind.TIMEOUT, timedelta(hours=1)),
    (SanctionKind.TIMEOUT, timedelta(days=1)),
    (SanctionKind.BAN, None),
]
REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def settings() -> PolicySettings:
    return ParamsFile(REPO_ROOT / PARAMS_FILE_NAME).section(POLICY_SECTION, PolicySettings)


@pytest.fixture(scope="module")
def corpus() -> RuleCorpus:
    return RuleCorpusLoader().load_directory(REPO_ROOT / "rulesets")


def test_the_crisis_rules_are_those_of_d40(settings: PolicySettings) -> None:
    assert set(settings.crisis_rule_ids) == set(D40_CRISIS_RULE_IDS)


def test_every_crisis_rule_exists_in_the_curated_corpus(
    settings: PolicySettings, corpus: RuleCorpus
) -> None:
    assert set(settings.crisis_rule_ids) <= set(corpus.rule_ids)


def test_the_standard_ladder_reaches_the_seven_day_timeout(settings: PolicySettings) -> None:
    cells = {cell.duration for row in settings.ladder.timeouts.values() for cell in row}
    assert timedelta(days=7) in cells


def test_every_curated_rule_can_be_decided_on_every_cell_of_the_grid(
    settings: PolicySettings, corpus: RuleCorpus
) -> None:
    engine = PolicyEngine.from_settings(settings, corpus.rulesets)
    crisis = set(settings.crisis_rule_ids)
    for cited in corpus.rules:
        for verdict, severities in D7_GRID.items():
            for severity in severities:
                decision = engine.decide(case(verdict, severity, prior=1, cited=cited))
                is_help = decision.action is Action.REMOVE_AND_POINT_TO_HELP
                assert is_help == (cited.rule_id in crisis and verdict is not Verdict.V0)


def test_the_standard_ladder_keeps_the_provisional_v0_values(settings: PolicySettings) -> None:
    minutes, hours, days = timedelta(minutes=10), timedelta(hours=1), timedelta(days=1)
    week = 7 * days
    assert settings.ladder.prior_band_floors == (0, 1, 3)
    assert {
        severity: tuple(cell.duration for cell in row)
        for severity, row in settings.ladder.timeouts.items()
    } == {
        1: (minutes, hours, 24 * hours),
        2: (hours, 24 * hours, week),
        3: (24 * hours, week, week),
    }


def test_only_hijos_de_fhs_brings_its_own_ladder(corpus: RuleCorpus) -> None:
    assert [r.ruleset_id for r in corpus.rulesets if r.sanctions is not None] == ["hijos-de-fhs"]


def test_hijos_de_fhs_carries_the_ladder_the_owner_approved(corpus: RuleCorpus) -> None:
    ruleset = next(r for r in corpus.rulesets if r.ruleset_id == HIJOS_DE_FHS)
    ladder = ruleset.sanctions
    assert ladder is not None
    assert ladder.prior_band_floors == (0, 2, 3, 4)
    assert {
        severity: [(cell.kind, cell.duration) for cell in row]
        for severity, row in ladder.timeouts.items()
    } == {1: LADDER_CELLS, 2: LADDER_CELLS, 3: LADDER_CELLS}


def test_the_discretion_flagged_rules_carry_no_sanction_hint(corpus: RuleCorpus) -> None:
    flagged = {r.rule_id: r.sanction_hint for r in corpus.rules if r.discretion_flag}
    assert {"reddit-askdocs-06", "reddit-spain-16"} <= set(flagged)
    assert {flagged[rule_id] for rule_id in ("reddit-askdocs-06", "reddit-spain-16")} == {None}


@pytest.mark.parametrize(
    ("prior", "expected"),
    [
        (0, (Action.CONTENT_ACTION, None)),
        (1, (Action.CONTENT_ACTION, None)),
        (2, (Action.TIMEOUT, timedelta(hours=1))),
        (3, (Action.TIMEOUT, timedelta(days=1))),
        (4, (Action.BAN, None)),
        (9, (Action.BAN, None)),
    ],
)
@pytest.mark.parametrize("severity", [1, 2, 3])
def test_hijos_de_fhs_v2_decisions_follow_its_ladder_by_history(
    settings: PolicySettings,
    corpus: RuleCorpus,
    prior: int,
    expected: tuple[Action, timedelta | None],
    severity: int,
) -> None:
    engine = PolicyEngine.from_settings(settings, corpus.rulesets)
    cited = next(r for r in corpus.rules if r.rule_id == f"{HIJOS_DE_FHS}-02")
    assert not cited.discretion_flag
    assert cited.sanction_hint is None
    decision = engine.decide(case(Verdict.V2, severity, prior=prior, cited=cited))
    assert (decision.action, decision.duration) == expected
