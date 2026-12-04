"""Stage 1 of the judge cascade: asks the local judge for the verdict of every pair (D29)."""

from dataclasses import dataclass

import polars as pl

from banhammer.labeling.constants import (
    ANSWER_SOURCE_COLUMN,
    CONFIDENCE_COLUMN,
    DISCRETION_USED_COLUMN,
    PAIR_ID_COLUMN,
    PARENT_TEXT_COLUMN,
    RULE_IDS_COLUMN,
    RULESET_ID_COLUMN,
    SEVERITY_COLUMN,
    SHUFFLE_SEED_COLUMN,
    TEXT_COLUMN,
    VERDICT_COLUMN,
    AnswerSource,
)
from banhammer.labeling.errors import JudgeAttemptsExhaustedError, JudgeRejectedError
from banhammer.labeling.judge_client import JudgeClient, JudgeUsage
from banhammer.labeling.unanswered_guard import UnansweredGuard
from banhammer.labeling.verdict_answer import VerdictAnswer
from banhammer.labeling.verdict_prompt import ShuffleSeeder, VerdictItem, VerdictPrompt

ANSWER_COLUMNS: dict[str, pl.DataType | type[pl.DataType]] = {
    PAIR_ID_COLUMN: pl.String,
    RULE_IDS_COLUMN: pl.List(pl.String),
    VERDICT_COLUMN: pl.String,
    SEVERITY_COLUMN: pl.Int64,
    CONFIDENCE_COLUMN: pl.Float64,
    DISCRETION_USED_COLUMN: pl.Boolean,
    ANSWER_SOURCE_COLUMN: pl.String,
    SHUFFLE_SEED_COLUMN: pl.Int64,
}
ANSWER_SCHEMA = pl.Schema(ANSWER_COLUMNS)
UNANSWERED_REMEDY = (
    "if the judge refuses them for a known reason, such as pairs longer than its context, raise "
    "labeling.max_consecutive_invalid and labeling.max_invalid_share in params.yaml (raise both "
    "if the refusals are expected); otherwise the judge, the prompt or the schema is wrong"
)


@dataclass(frozen=True)
class _Outcome:
    pair_id: str
    shuffle_seed: int
    source: AnswerSource
    answer: VerdictAnswer | None

    def row(self) -> dict[str, object]:
        answer = self.answer
        return {
            PAIR_ID_COLUMN: self.pair_id,
            RULE_IDS_COLUMN: None if answer is None else list(answer.rule_ids),
            VERDICT_COLUMN: None if answer is None else answer.verdict.value,
            SEVERITY_COLUMN: None if answer is None else answer.severity,
            CONFIDENCE_COLUMN: None if answer is None else answer.confidence,
            DISCRETION_USED_COLUMN: None if answer is None else answer.discretion_used,
            ANSWER_SOURCE_COLUMN: self.source.value,
            SHUFFLE_SEED_COLUMN: self.shuffle_seed,
        }


class Stage1Labeler:
    """Asks the judge about each pair through the call cache and the budget (D24).

    The pairs are taken in order of ruleset, then pair id, so the prompt prefix of a ruleset is
    computed once by the server (D17). A pair the judge cannot answer is kept with null fields
    and `answer_source` `rejected` (the judge refused it, e.g. it is too long) or `exhausted`
    (every attempt failed or gave an answer outside the schema, an unknown rule id included),
    and the run goes on; such a pair goes to Stage 2. A judge that is gone, a bad key or a spent
    budget stop the run, and so do the two limits of `UnansweredGuard`. The answers already
    stored stay in the call cache.

    The labeler owns the judge client; `usage` reports what it cost.
    """

    def __init__(
        self,
        judge: JudgeClient,
        prompt: VerdictPrompt,
        seeder: ShuffleSeeder,
        max_consecutive_invalid: int,
        max_invalid_share: float,
    ) -> None:
        """Take the judge client, the prompt, the shuffle seeder and the two limits."""
        self._judge = judge
        self._prompt = prompt
        self._seeder = seeder
        self._max_consecutive_invalid = max_consecutive_invalid
        self._max_invalid_share = max_invalid_share

    @property
    def usage(self) -> JudgeUsage:
        """What the judge cost so far, as the client reports it."""
        return self._judge.usage

    def label(self, items: pl.DataFrame) -> pl.DataFrame:
        """One row per pair of `items`, sorted by ruleset and pair id, with the answer fields.

        `items` has the columns `pair_id`, `ruleset_id`, `parent_text` and `text`, one row per
        pair.

        Raises:
            InvalidStreakError: Too many pairs in a row were left unanswered.
            InvalidShareError: The unanswered pairs are above `max_invalid_share` of all.
            BudgetExceededError: The judge budget is spent before every pair is answered.
            JudgeError: A judge call failed; the answers received so far stay in the cache.
        """
        ordered = items.sort(RULESET_ID_COLUMN, PAIR_ID_COLUMN)
        guard = UnansweredGuard(
            ordered.height,
            self._max_consecutive_invalid,
            self._max_invalid_share,
            subject="pairs",
            remedy=UNANSWERED_REMEDY,
        )
        rows: list[dict[str, object]] = []
        for record in ordered.iter_rows(named=True):
            outcome = self._ask(record)
            guard.record(unanswered=outcome.answer is None)
            rows.append(outcome.row())
        return pl.DataFrame(rows, schema=ANSWER_SCHEMA)

    def _ask(self, record: dict[str, object]) -> _Outcome:
        item = VerdictItem.model_validate(
            {
                "pair_id": record[PAIR_ID_COLUMN],
                "ruleset_id": record[RULESET_ID_COLUMN],
                "parent": record[PARENT_TEXT_COLUMN],
                "message": record[TEXT_COLUMN],
            }
        )
        seed = self._seeder.seed(item.pair_id)
        request = self._prompt.request(item, seed)
        try:
            answer = self._judge.ask(request, self._prompt.answer_model(item.ruleset_id))
        except JudgeRejectedError:
            return _Outcome(item.pair_id, seed, AnswerSource.REJECTED, None)
        except JudgeAttemptsExhaustedError:
            return _Outcome(item.pair_id, seed, AnswerSource.EXHAUSTED, None)
        source = AnswerSource.CACHE if answer.from_cache else AnswerSource.JUDGE
        return _Outcome(item.pair_id, seed, source, answer.parsed)
