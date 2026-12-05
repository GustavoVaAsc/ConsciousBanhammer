"""The pairs of a synthetic check: each example with every rule of its ruleset as a hit."""

from collections.abc import Sequence

from banhammer.labeling.constants import EVERY_RULE_P_YES
from banhammer.labeling.errors import SyntheticExampleError
from banhammer.labeling.hit_detector import HitReading
from banhammer.labeling.pair_scope import ScopedPair
from banhammer.labeling.synthetic_records import SyntheticExample
from banhammer.labeling.verdict_prompt import VerdictItem
from banhammer.rules import Ruleset


class SyntheticScope:
    """Turns synthetic examples into the pairs the Step-B panel is asked about.

    A synthetic example has no Step A, because it was written against one rule and the panel
    must choose the rule itself. Every rule of its ruleset is therefore presented as a hit (a
    reading of `p_yes` 1), which is the one input `StepBPanel` and the Step-B prompt already take
    from a detector, so the prompt is not forked and the model sees all the rules, in an order
    shuffled from the example id, exactly as it sees the hit rules of a pool pair.
    """

    def __init__(self, rulesets: Sequence[Ruleset]) -> None:
        """Index the rules of each ruleset, in the order of the ruleset file."""
        self._hits = {
            ruleset.ruleset_id: tuple(
                HitReading(rule_id=rule.rule_id, p_yes=EVERY_RULE_P_YES) for rule in ruleset.rules
            )
            for ruleset in rulesets
        }
        self._rule_ids = {
            ruleset_id: frozenset(hit.rule_id for hit in hits)
            for ruleset_id, hits in self._hits.items()
        }

    def rule_ids(self, ruleset_id: str) -> frozenset[str]:
        """The rule ids of the ruleset `ruleset_id`, which must be in the corpus."""
        return self._rule_ids[ruleset_id]

    def pairs(self, examples: Sequence[SyntheticExample]) -> list[ScopedPair]:
        """The pairs of `examples`, in their order.

        Raises:
            SyntheticExampleError: Some examples name a ruleset that is not in the corpus, or a
                rule that is not in their ruleset. The message gives counts, never an id or a
                text.
        """
        known = [example for example in examples if example.ruleset_id in self._rule_ids]
        unknown_rules = sum(
            example.rule_id not in self._rule_ids[example.ruleset_id] for example in known
        )
        if len(known) < len(examples) or unknown_rules:
            message = (
                f"{len(examples) - len(known)} example(s) name a ruleset that is not in the "
                f"corpus and {unknown_rules} a rule that is not in their ruleset"
            )
            raise SyntheticExampleError(message)
        return [
            ScopedPair(
                VerdictItem(
                    pair_id=example.example_id,
                    ruleset_id=example.ruleset_id,
                    parent=example.parent,
                    message=example.message,
                ),
                self._hits[example.ruleset_id],
            )
            for example in examples
        ]
