"""Builders and Hypothesis strategies of the policy tests.

`D7_GRID` is written out literally and on purpose: it is the independent oracle the engine's
grid check is tested against, so it must not be derived from `core.constants`. The order of
actions comes from the code under test (`Action.rank`, `Sanction.order_key`), whose own order is
pinned by literal lists in `tests/policy/test_package.py` and `tests/core/test_sanctions.py`.
"""

from datetime import timedelta
from typing import Any

from hypothesis import strategies as st

from banhammer.core.constants import SanctionKind, Verdict
from banhammer.core.sanctions import Sanction, SanctionLadderSpec
from banhammer.policy import (
    PolicyCase,
    PolicyDecision,
    PolicyEngine,
    PolicySettings,
    ViolationHistory,
)
from banhammer.rules import RuleRecord, Ruleset
from rule_corpus_builders import make_rule, make_ruleset

D7_GRID = {
    Verdict.V0: frozenset({0}),
    Verdict.V1: frozenset({1, 2}),
    Verdict.V2: frozenset({1, 2, 3}),
    Verdict.V3: frozenset({1, 2, 3}),
}
D40_CRISIS_RULE_IDS = (
    "reddit-mentalhealth-07",
    "reddit-mentalhealth-09",
    "reddit-mentalhealth-10",
    "reddit-askdocs-02",
)
CRISIS_ID = D40_CRISIS_RULE_IDS[0]
T1, T2, T3, T4 = (Sanction.model_validate(text) for text in ("PT10M", "PT1H", "P1D", "P7D"))
BAN = Sanction.model_validate("ban")
CONTENT = Sanction.model_validate("content_action")
COMMUNITY_ID = "lax"
CRISIS_RULESET_ID = "reddit-mentalhealth"
HINT_PHRASE = "short hint"
NO_DURATION = timedelta(0)


def decision_key(decision: PolicyDecision) -> tuple[int, timedelta]:
    """Position of an ordinary decision in the order of actions: its rank, then its length."""
    ranked = decision.action.rank
    assert ranked is not None
    return ranked, decision.duration or NO_DURATION


def timeout(text: str) -> Sanction:
    return Sanction.model_validate(text)


def sanction_of(decision: PolicyDecision) -> Sanction:
    return Sanction(kind=SanctionKind(decision.action.value), duration=decision.duration)


def standard_ladder() -> SanctionLadderSpec:
    return SanctionLadderSpec.model_validate(
        {
            "prior_band_floors": (0, 1, 3),
            "timeouts": {
                1: ("PT10M", "PT1H", "P1D"),
                2: ("PT1H", "P1D", "P7D"),
                3: ("P1D", "P7D", "P7D"),
            },
        }
    )


def community_ladder() -> SanctionLadderSpec:
    """A ladder unlike the standard one at every cell: two bands, a ban and a three-day mute."""
    return SanctionLadderSpec.model_validate(
        {
            "prior_band_floors": (0, 2),
            "timeouts": {
                1: ("content_action", "PT30M"),
                2: ("PT30M", "P3D"),
                3: ("P3D", "ban"),
            },
        }
    )


def standard_settings(**overrides: Any) -> PolicySettings:
    fields: dict[str, Any] = {
        "ladder": standard_ladder(),
        "hint_actions": {"ban": BAN, "immediate ban": BAN},
        "crisis_rule_ids": D40_CRISIS_RULE_IDS,
    }
    return PolicySettings(**(fields | overrides))


def community_ruleset(
    ladder: SanctionLadderSpec | None = None, ruleset_id: str = COMMUNITY_ID
) -> Ruleset:
    ruleset = make_ruleset(
        ruleset_id, [(f"{ruleset_id}-01", "No insults."), (f"{ruleset_id}-07", "No self-harm.")]
    )
    return ruleset.model_copy(
        update={"sanctions": ladder if ladder is not None else community_ladder()}
    )


def standard_engine() -> PolicyEngine:
    return PolicyEngine.from_settings(standard_settings())


def community_engine(ladder: SanctionLadderSpec | None = None) -> PolicyEngine:
    return PolicyEngine.from_settings(standard_settings(), [community_ruleset(ladder)])


def rule(rule_id: str = "plain-01", **overrides: Any) -> RuleRecord:
    return make_rule(rule_id, "plain", "No insults.", **overrides)


def community_rule(**overrides: Any) -> RuleRecord:
    return make_rule(f"{COMMUNITY_ID}-01", COMMUNITY_ID, "No insults.", **overrides)


def case(
    verdict: Verdict,
    severity: int,
    *,
    prior: int = 0,
    cited: RuleRecord | None = None,
) -> PolicyCase:
    return PolicyCase(
        verdict=verdict,
        severity=severity,
        rule=cited if cited is not None else (None if verdict is Verdict.V0 else rule()),
        history=ViolationHistory(prior_violations=prior),
    )


valid_pairs = st.sampled_from(
    [(verdict, severity) for verdict, severities in D7_GRID.items() for severity in severities]
)
priors = st.integers(min_value=0, max_value=60)
hint_texts = st.sampled_from([None, "ban", "  Immediate   BAN ", f" {HINT_PHRASE.upper()}"])
sanctions = st.one_of(
    st.just(BAN),
    st.integers(min_value=1, max_value=20_000).map(
        lambda minutes: Sanction(kind=SanctionKind.TIMEOUT, duration=timedelta(minutes=minutes))
    ),
)


@st.composite
def ladders(draw: st.DrawFn) -> SanctionLadderSpec:
    """A valid ladder: any floors and cells, never milder to the right or below."""
    extra_floors = draw(st.sets(st.integers(min_value=1, max_value=40), max_size=4))
    floors = (0, *sorted(extra_floors))
    pool_cells = draw(st.lists(st.one_of(st.just(CONTENT), sanctions), min_size=1, max_size=6))
    pool = sorted({cell.order_key: cell for cell in pool_cells}.values(), key=lambda c: c.order_key)
    top = len(pool) - 1
    steps: list[list[int]] = []
    for severity_index in range(3):
        row: list[int] = []
        for band in range(len(floors)):
            below = steps[severity_index - 1][band] if severity_index else 0
            left = row[band - 1] if band else 0
            row.append(draw(st.integers(min_value=max(below, left), max_value=top)))
        steps.append(row)
    timeouts = {
        severity: tuple(pool[step] for step in row) for severity, row in enumerate(steps, start=1)
    }
    return SanctionLadderSpec(prior_band_floors=floors, timeouts=timeouts)


@st.composite
def policy_settings(draw: st.DrawFn) -> PolicySettings:
    """A generated standard ladder and a hint phrase that states any sanction, even a mild one."""
    return standard_settings(
        ladder=draw(ladders()),
        hint_actions={"ban": BAN, "immediate ban": BAN, HINT_PHRASE: draw(sanctions)},
    )


@st.composite
def engines(draw: st.DrawFn) -> PolicyEngine:
    """An engine with a generated standard ladder and a generated ladder for the community."""
    return PolicyEngine.from_settings(draw(policy_settings()), [community_ruleset(draw(ladders()))])


cited_rules = st.sampled_from(["plain", COMMUNITY_ID])


def ordinary_rule(ruleset: str, hint: str | None) -> RuleRecord:
    if ruleset == COMMUNITY_ID:
        return community_rule(sanction_hint=hint)
    return rule(sanction_hint=hint)


ordinary_rules = st.builds(ordinary_rule, cited_rules, hint_texts)
