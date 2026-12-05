import json
from pathlib import Path
from typing import Any

from banhammer.core.constants import Language, Verdict
from banhammer.labeling import (
    PairLabel,
    StepBFailure,
    SyntheticExample,
    SyntheticScope,
    SyntheticScreen,
)
from stage1_double import alpha_ruleset, beta_ruleset
from training_data_scenario import FlagByText


def example(example_id: str = "b01-001", **changes: Any) -> SyntheticExample:
    ruleset = changes.pop("ruleset", "alpha")
    for short, name in (("verdict", "target_verdict"), ("severity", "target_severity")):
        if short in changes:
            changes[name] = changes.pop(short)
    values: dict[str, Any] = {
        "example_id": example_id,
        "ruleset_file": f"rulesets/{ruleset}.yaml",
        "rule_id": f"{ruleset}-01",
        "target_verdict": Verdict.V2,
        "target_severity": 2,
        "language": Language.ES,
        "parent": None,
        "message": f"<{example_id}>",
        "rationale": f"<why {example_id}>",
    }
    return SyntheticExample.model_validate(values | changes)


def write_examples(directory: Path, examples: list[SyntheticExample]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "synthetic_examples.jsonl").write_text(
        "".join(item.model_dump_json() + "\n" for item in examples), encoding="utf-8"
    )


def scope() -> SyntheticScope:
    return SyntheticScope((alpha_ruleset(), beta_ruleset()))


def screen(*flagged: str) -> SyntheticScreen:
    return SyntheticScreen(FlagByText(*flagged), scope())


def label(
    example_id: str,
    lead: tuple[Verdict, int, tuple[str, ...]] | None,
    second: tuple[Verdict, int, tuple[str, ...]] | None,
) -> PairLabel:
    return PairLabel(
        pair_id=example_id,
        hit_rule_ids=("alpha-01", "alpha-02", "alpha-03"),
        verdict=None if lead is None else lead[0],
        severity=None if lead is None else lead[1],
        rule_ids=None if lead is None else lead[2],
        lead_failure=StepBFailure.REFUSED if lead is None else None,
        second_verdict=None if second is None else second[0],
        second_severity=None if second is None else second[1],
        second_rule_ids=None if second is None else second[2],
        second_failure=StepBFailure.FAILED if second is None else None,
        agree=None if lead is None or second is None else lead[0] is second[0],
    )


def answer_json(verdict: str, severity: int, rule_ids: list[str]) -> str:
    return json.dumps(
        {"verdict": verdict, "severity": severity, "rule_ids": rule_ids, "discretion_used": False}
    )
