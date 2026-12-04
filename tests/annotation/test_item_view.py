from annotation_items import make_item, make_label
from banhammer.annotation import render_item
from banhammer.annotation.constants import INVOCATION_LINE, NO_PARENT_TEXT
from banhammer.core.constants import Verdict


def test_the_ruleset_is_numbered_with_scope_and_exceptions() -> None:
    view = render_item(make_item("p"), None)
    assert view.ruleset_text.startswith(
        "1. [rs-1] placeholder rule text 1\n   Scope: placeholder scope"
    )
    assert "   Exceptions: placeholder exception" in view.ruleset_text
    assert "2. [rs-2] placeholder rule text 2" in view.ruleset_text
    assert view.prefill is None


def test_the_parent_and_the_message_are_shown_and_a_missing_parent_is_said() -> None:
    with_parent = render_item(make_item("p"), None)
    assert with_parent.parent_text == "placeholder parent"
    assert with_parent.message_text == "placeholder message of p"
    assert render_item(make_item("p", parent=None), None).parent_text == NO_PARENT_TEXT


def test_a_record_in_force_prefills_the_form_with_rule_numbers() -> None:
    label = make_label("p", verdict=Verdict.V2, severity=3, rule_ids=("rs-3", "rs-1"))
    view = render_item(make_item("p"), label)
    assert view.prefill is not None
    assert (view.prefill.verdict, view.prefill.severity) == ("V2", 3)
    assert (view.prefill.primary_rule, view.prefill.other_rules) == (3, (1,))
    assert not view.prefill.cannot_judge


def test_a_cannot_judge_record_prefills_the_checkbox_and_nothing_else() -> None:
    label = make_label("p", verdict=None, severity=None, rule_ids=())
    view = render_item(make_item("p"), label)
    assert view.prefill is not None
    assert view.prefill.verdict is None
    assert view.prefill.primary_rule is None
    assert view.prefill.cannot_judge


def test_a_cut_bot_command_gets_a_plain_line_and_no_cut_gets_none() -> None:
    cut = render_item(make_item("p", invocation="!rep"), None)
    assert cut.invocation_line == INVOCATION_LINE.format(invocation="!rep")
    assert cut.invocation_line == "Bot command removed: !rep"
    assert render_item(make_item("p"), None).invocation_line is None
