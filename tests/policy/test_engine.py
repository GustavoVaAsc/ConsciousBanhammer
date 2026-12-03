"""Engine tests; the monotonicity properties hold for ordinary rules only.

Ordinary means no discretion flag and not a crisis rule (D8, section 6.4): `human_review` and
`remove_and_point_to_help` sit outside the order of actions, so the properties never draw them.
"""

from datetime import timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from banhammer.core.constants import Verdict
from banhammer.core.sanctions import Sanction, SanctionLadderSpec
from banhammer.policy import (
    Action,
    Basis,
    DuplicateRulesetError,
    MissingRuleError,
    PolicyCase,
    PolicyEngine,
    UnknownSanctionHintError,
    ViolationHistory,
)
from banhammer.rules import RuleRecord
from policy_builders import (
    BAN,
    COMMUNITY_ID,
    CONTENT,
    CRISIS_ID,
    CRISIS_RULESET_ID,
    D7_GRID,
    T1,
    T3,
    T4,
    case,
    cited_rules,
    community_engine,
    community_rule,
    community_ruleset,
    decision_key,
    engines,
    hint_texts,
    ladders,
    ordinary_rule,
    ordinary_rules,
    priors,
    rule,
    sanction_of,
    standard_engine,
    standard_settings,
    timeout,
    valid_pairs,
)
from rule_corpus_builders import make_rule, make_ruleset


def test_v0_is_no_action() -> None:
    decision = standard_engine().decide(case(Verdict.V0, 0))
    assert (decision.action, decision.basis) == (Action.NO_ACTION, Basis.VERDICT_NO_VIOLATION)


@pytest.mark.parametrize("prior", [0, 1, 7])
def test_v1_is_a_content_action_and_history_never_escalates_it(prior: int) -> None:
    decision = standard_engine().decide(case(Verdict.V1, 2, prior=prior))
    assert (decision.action, decision.basis) == (Action.CONTENT_ACTION, Basis.VERDICT_CONTENT)


@pytest.mark.parametrize(
    ("severity", "prior", "expected"),
    [(1, 0, T1), (2, 1, T3), (3, 3, T4)],
)
def test_v2_takes_the_cell_of_the_ladder(severity: int, prior: int, expected: Sanction) -> None:
    decision = standard_engine().decide(case(Verdict.V2, severity, prior=prior))
    assert (sanction_of(decision), decision.basis) == (expected, Basis.LADDER_TABLE)


@pytest.mark.parametrize(("severity", "prior"), [(1, 0), (3, 9)])
def test_v3_is_a_ban(severity: int, prior: int) -> None:
    decision = standard_engine().decide(case(Verdict.V3, severity, prior=prior))
    assert (decision.action, decision.basis) == (Action.BAN, Basis.VERDICT_BAN)


@pytest.mark.parametrize("verdict", [Verdict.V2, Verdict.V3])
def test_a_rule_hint_overrides_the_table(verdict: Verdict) -> None:
    decision = standard_engine().decide(case(verdict, 1, cited=rule(sanction_hint="Immediate ban")))
    assert (decision.action, decision.basis) == (Action.BAN, Basis.SANCTION_HINT)


def test_a_hint_milder_than_the_verdict_still_wins() -> None:
    engine = PolicyEngine.from_settings(standard_settings(hint_actions={"short mute": T1}))
    decision = engine.decide(case(Verdict.V3, 3, prior=9, cited=rule(sanction_hint="short mute")))
    assert sanction_of(decision) == T1


def test_a_hint_of_a_v1_is_not_read() -> None:
    cited = rule(sanction_hint="shadowban")
    assert (
        standard_engine().decide(case(Verdict.V1, 1, cited=cited)).action is Action.CONTENT_ACTION
    )


@pytest.mark.parametrize("verdict", [Verdict.V2, Verdict.V3])
def test_a_hint_the_settings_do_not_map_is_an_error(verdict: Verdict) -> None:
    with pytest.raises(UnknownSanctionHintError):
        standard_engine().decide(case(verdict, 1, cited=rule(sanction_hint="shadowban")))


@pytest.mark.parametrize("verdict", [Verdict.V1, Verdict.V2, Verdict.V3])
def test_a_cited_rule_is_required_from_v1_up(verdict: Verdict) -> None:
    uncited = PolicyCase(
        verdict=verdict, severity=1, rule=None, history=ViolationHistory(prior_violations=0)
    )
    with pytest.raises(MissingRuleError):
        standard_engine().decide(uncited)


def test_the_discretion_flag_wins_over_a_sanction_hint() -> None:
    cited = rule(discretion_flag=True, sanction_hint="immediate ban")
    decision = standard_engine().decide(case(Verdict.V3, 3, prior=5, cited=cited))
    assert (decision.action, decision.basis) == (Action.HUMAN_REVIEW, Basis.DISCRETION_FLAG)


def test_the_discretion_flag_does_not_touch_v0_or_v1() -> None:
    engine = standard_engine()
    flagged = rule(discretion_flag=True)
    assert engine.decide(case(Verdict.V0, 0, cited=flagged)).action is Action.NO_ACTION
    assert engine.decide(case(Verdict.V1, 1, cited=flagged)).action is Action.CONTENT_ACTION


def test_a_crisis_rule_beats_a_discretion_flag_and_an_unreadable_hint() -> None:
    cited = rule(CRISIS_ID, discretion_flag=True, sanction_hint="shadowban")
    decision = standard_engine().decide(case(Verdict.V3, 3, prior=9, cited=cited))
    assert (decision.action, decision.basis) == (
        Action.REMOVE_AND_POINT_TO_HELP,
        Basis.CRISIS_RULE,
    )


def test_a_v0_verdict_on_a_crisis_rule_is_no_action_because_it_is_no_hit() -> None:
    decision = standard_engine().decide(case(Verdict.V0, 0, cited=rule(CRISIS_ID)))
    assert (decision.action, decision.basis) == (Action.NO_ACTION, Basis.VERDICT_NO_VIOLATION)


@given(
    pair=valid_pairs.filter(lambda pair: pair[0] is not Verdict.V0),
    prior=priors,
    discretion=st.booleans(),
    hint=hint_texts,
)
def test_a_v1_to_v3_hit_on_a_crisis_rule_is_answered_with_help(
    pair: tuple[Verdict, int], prior: int, discretion: bool, hint: str | None
) -> None:
    verdict, severity = pair
    cited = rule(CRISIS_ID, discretion_flag=discretion, sanction_hint=hint)
    decision = standard_engine().decide(case(verdict, severity, prior=prior, cited=cited))
    assert (decision.action, decision.basis) == (
        Action.REMOVE_AND_POINT_TO_HELP,
        Basis.CRISIS_RULE,
    )


def test_a_rule_next_to_a_crisis_rule_is_an_ordinary_rule() -> None:
    cited = rule("reddit-mentalhealth-11")
    assert standard_engine().decide(case(Verdict.V3, 2, cited=cited)).action is Action.BAN


@given(pair=valid_pairs, prior=priors, discretion=st.booleans(), hint=hint_texts)
def test_a_crisis_rule_never_yields_a_sanction(
    pair: tuple[Verdict, int], prior: int, discretion: bool, hint: str | None
) -> None:
    verdict, severity = pair
    cited = rule(CRISIS_ID, discretion_flag=discretion, sanction_hint=hint)
    decision = standard_engine().decide(case(verdict, severity, prior=prior, cited=cited))
    assert not decision.action.is_sanction


@given(
    pair=valid_pairs.filter(lambda pair: pair[0] in {Verdict.V2, Verdict.V3}),
    prior=priors,
    hint=hint_texts,
)
def test_the_discretion_flag_always_yields_human_review_for_v2_and_v3(
    pair: tuple[Verdict, int], prior: int, hint: str | None
) -> None:
    verdict, severity = pair
    cited = rule(discretion_flag=True, sanction_hint=hint)
    decision = standard_engine().decide(case(verdict, severity, prior=prior, cited=cited))
    assert decision.action is Action.HUMAN_REVIEW


@given(
    engine=engines(),
    cited=ordinary_rules,
    verdict=st.sampled_from([Verdict.V1, Verdict.V2, Verdict.V3]),
    prior=priors,
    data=st.data(),
)
def test_an_ordinary_rule_never_gets_a_milder_action_for_a_higher_severity(
    engine: PolicyEngine,
    cited: RuleRecord,
    verdict: Verdict,
    prior: int,
    data: st.DataObject,
) -> None:
    severity = data.draw(st.sampled_from(sorted(D7_GRID[verdict] - {max(D7_GRID[verdict])})))
    milder = engine.decide(case(verdict, severity, prior=prior, cited=cited))
    harsher = engine.decide(case(verdict, severity + 1, prior=prior, cited=cited))
    assert decision_key(harsher) >= decision_key(milder)


@given(engine=engines(), cited=ordinary_rules, pair=valid_pairs, prior=priors)
def test_an_ordinary_rule_never_gets_a_milder_action_for_more_prior_violations(
    engine: PolicyEngine, cited: RuleRecord, pair: tuple[Verdict, int], prior: int
) -> None:
    verdict, severity = pair
    fewer = engine.decide(case(verdict, severity, prior=prior, cited=cited))
    more = engine.decide(case(verdict, severity, prior=prior + 1, cited=cited))
    assert decision_key(more) >= decision_key(fewer)


@given(
    engine=engines(),
    cited=ordinary_rules,
    severity=st.sampled_from([1, 2, 3]),
    prior=priors,
    verdicts=st.sampled_from(
        [(Verdict.V1, Verdict.V2), (Verdict.V2, Verdict.V3), (Verdict.V1, Verdict.V3)]
    ),
)
def test_an_ordinary_rule_never_gets_a_milder_action_for_a_higher_verdict(
    engine: PolicyEngine,
    cited: RuleRecord,
    severity: int,
    prior: int,
    verdicts: tuple[Verdict, Verdict],
) -> None:
    lower, higher = verdicts
    if severity not in D7_GRID[lower]:
        severity = 1
    milder = engine.decide(case(lower, severity, prior=prior, cited=cited))
    harsher = engine.decide(case(higher, severity, prior=prior, cited=cited))
    assert decision_key(harsher) >= decision_key(milder)


@given(engine=engines(), cited=ordinary_rules, pair=valid_pairs, prior=priors)
def test_an_ordinary_rule_always_lands_on_the_ladder(
    engine: PolicyEngine, cited: RuleRecord, pair: tuple[Verdict, int], prior: int
) -> None:
    verdict, severity = pair
    decision = engine.decide(case(verdict, severity, prior=prior, cited=cited))
    floor = {Verdict.V0: Action.NO_ACTION, Verdict.V1: Action.CONTENT_ACTION}.get(verdict)
    assert decision.action not in {Action.HUMAN_REVIEW, Action.REMOVE_AND_POINT_TO_HELP}
    assert (decision.duration is not None) == (decision.action is Action.TIMEOUT)
    if floor is not None:
        assert decision.action is floor
    else:
        assert decision.action.rank is not None
        assert decision.action.rank >= (Action.CONTENT_ACTION.rank or 0)


def band_of(floors: tuple[int, ...], prior: int) -> int:
    return max(index for index, floor in enumerate(floors) if floor <= prior)


@given(
    standard=ladders(),
    community=ladders(),
    ruleset=cited_rules,
    severity=st.sampled_from([1, 2, 3]),
    prior=priors,
)
def test_a_v2_decision_is_the_cell_of_the_ladder_of_the_cited_ruleset(
    standard: SanctionLadderSpec,
    community: SanctionLadderSpec,
    ruleset: str,
    severity: int,
    prior: int,
) -> None:
    engine = PolicyEngine.from_settings(
        standard_settings(ladder=standard), [community_ruleset(community)]
    )
    ladder = community if ruleset == COMMUNITY_ID else standard
    decision = engine.decide(
        case(Verdict.V2, severity, prior=prior, cited=ordinary_rule(ruleset, None))
    )
    band = max(index for index, floor in enumerate(ladder.prior_band_floors) if floor <= prior)
    assert (sanction_of(decision), decision.basis) == (
        ladder.timeouts[severity][band],
        Basis.LADDER_TABLE,
    )


@given(engine=engines(), severity=st.sampled_from([1, 2, 3]), prior=priors)
def test_a_v3_verdict_is_a_ban_whatever_the_ladder_says(
    engine: PolicyEngine, severity: int, prior: int
) -> None:
    for cited in (rule(), community_rule()):
        decision = engine.decide(case(Verdict.V3, severity, prior=prior, cited=cited))
        assert (decision.action, decision.basis) == (Action.BAN, Basis.VERDICT_BAN)


@given(engine=engines(), ruleset=cited_rules, pair=valid_pairs, prior=priors, hint=hint_texts)
def test_the_discretion_flag_beats_every_ladder(
    engine: PolicyEngine, ruleset: str, pair: tuple[Verdict, int], prior: int, hint: str | None
) -> None:
    verdict, severity = pair
    if verdict not in {Verdict.V2, Verdict.V3}:
        return
    cited = ordinary_rule(ruleset, hint).model_copy(update={"discretion_flag": True})
    assert engine.decide(case(verdict, severity, prior=prior, cited=cited)).action is (
        Action.HUMAN_REVIEW
    )


@given(standard=ladders(), community=ladders(), pair=valid_pairs, prior=priors, hint=hint_texts)
def test_a_crisis_rule_of_a_community_with_a_ladder_is_still_answered_with_help(
    standard: SanctionLadderSpec,
    community: SanctionLadderSpec,
    pair: tuple[Verdict, int],
    prior: int,
    hint: str | None,
) -> None:
    verdict, severity = pair
    if verdict is Verdict.V0:
        return
    engine = PolicyEngine.from_settings(
        standard_settings(ladder=standard), [community_ruleset(community, CRISIS_RULESET_ID)]
    )
    cited = make_rule(CRISIS_ID, CRISIS_RULESET_ID, "No plans of self-harm.", sanction_hint=hint)
    decision = engine.decide(case(verdict, severity, prior=prior, cited=cited))
    assert (decision.action, decision.basis) == (
        Action.REMOVE_AND_POINT_TO_HELP,
        Basis.CRISIS_RULE,
    )


@pytest.mark.parametrize(
    ("severity", "prior", "expected"),
    [
        (1, 0, CONTENT),
        (1, 2, timeout("PT30M")),
        (2, 1, timeout("PT30M")),
        (2, 2, timeout("P3D")),
        (3, 0, timeout("P3D")),
        (3, 9, BAN),
    ],
)
def test_a_community_with_a_ladder_gets_its_own_cell(
    severity: int, prior: int, expected: Sanction
) -> None:
    decision = community_engine().decide(
        case(Verdict.V2, severity, prior=prior, cited=community_rule())
    )
    assert (sanction_of(decision), decision.basis) == (expected, Basis.LADDER_TABLE)


def test_a_rule_of_another_ruleset_still_gets_the_standard_ladder() -> None:
    decision = community_engine().decide(case(Verdict.V2, 1, prior=0))
    assert (sanction_of(decision), decision.basis) == (T1, Basis.LADDER_TABLE)


def test_a_ruleset_without_a_ladder_gets_the_standard_ladder() -> None:
    plain = make_ruleset("plain", [("plain-01", "No insults.")])
    engine = PolicyEngine.from_settings(standard_settings(), [plain, community_ruleset()])
    assert sanction_of(engine.decide(case(Verdict.V2, 2, prior=3))) == T4


def test_the_engine_without_rulesets_serves_the_standard_ladder_to_everyone() -> None:
    decision = standard_engine().decide(case(Verdict.V2, 1, prior=0, cited=community_rule()))
    assert sanction_of(decision) == T1


def test_a_v3_verdict_on_a_community_rule_is_a_ban_even_when_its_ladder_is_milder() -> None:
    decision = community_engine().decide(case(Verdict.V3, 1, prior=0, cited=community_rule()))
    assert (decision.action, decision.basis) == (Action.BAN, Basis.VERDICT_BAN)


def test_a_rule_hint_overrides_the_community_ladder() -> None:
    engine = PolicyEngine.from_settings(
        standard_settings(hint_actions={"short mute": T1}), [community_ruleset()]
    )
    cited = community_rule(sanction_hint="Short Mute")
    decision = engine.decide(case(Verdict.V2, 3, prior=9, cited=cited))
    assert (sanction_of(decision), decision.basis) == (T1, Basis.SANCTION_HINT)


def test_a_v1_verdict_on_a_community_rule_is_a_content_action_and_history_never_escalates_it() -> (
    None
):
    decision = community_engine().decide(case(Verdict.V1, 1, prior=9, cited=community_rule()))
    assert (decision.action, decision.basis) == (Action.CONTENT_ACTION, Basis.VERDICT_CONTENT)


def test_a_decision_of_a_timeout_carries_its_length() -> None:
    decision = community_engine().decide(case(Verdict.V2, 2, prior=2, cited=community_rule()))
    assert (decision.action, decision.duration) == (Action.TIMEOUT, timedelta(days=3))


def test_a_community_owns_its_discretion_flag_and_hints_by_design() -> None:
    engine = PolicyEngine.from_settings(
        standard_settings(hint_actions={"short mute": T1}), [community_ruleset()]
    )
    unflagged = community_rule(discretion_flag=False)
    assert engine.decide(case(Verdict.V2, 1, cited=unflagged)).basis is Basis.LADDER_TABLE
    flagged = community_rule(discretion_flag=True)
    assert engine.decide(case(Verdict.V2, 1, cited=flagged)).action is Action.HUMAN_REVIEW
    softened = community_rule(sanction_hint="short mute")
    decision = engine.decide(case(Verdict.V3, 3, prior=9, cited=softened))
    assert (sanction_of(decision), decision.basis) == (T1, Basis.SANCTION_HINT)


def test_a_rule_of_a_ruleset_the_engine_was_not_given_gets_the_standard_ladder() -> None:
    stranger = make_rule("elsewhere-01", "elsewhere", "No insults.")
    decision = community_engine().decide(case(Verdict.V2, 2, prior=3, cited=stranger))
    assert (sanction_of(decision), decision.basis) == (T4, Basis.LADDER_TABLE)


@given(
    first=ladders(),
    second=ladders(),
    ruleset_ids=st.sampled_from([("lax", "lax"), ("lax", "other"), ("other", "lax")]),
    carries=st.sampled_from([(True, True), (True, False), (False, True)]),
)
def test_a_second_ruleset_with_the_same_id_cannot_replace_a_ladder(
    first: SanctionLadderSpec,
    second: SanctionLadderSpec,
    ruleset_ids: tuple[str, str],
    carries: tuple[bool, bool],
) -> None:
    rulesets = [
        community_ruleset(ladder, ruleset_id).model_copy(
            update={"sanctions": ladder if carried else None}
        )
        for ladder, ruleset_id, carried in zip((first, second), ruleset_ids, carries, strict=True)
    ]
    if ruleset_ids[0] == ruleset_ids[1]:
        with pytest.raises(DuplicateRulesetError, match="lax"):
            PolicyEngine.from_settings(standard_settings(), rulesets)
    else:
        PolicyEngine.from_settings(standard_settings(), rulesets)
