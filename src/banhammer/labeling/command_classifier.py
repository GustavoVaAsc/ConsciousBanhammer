"""Finds candidate commands among messages and asks the judge about each."""

from collections.abc import Sequence

import polars as pl

from banhammer.labeling.command_prompt import CommandPrompt, CommandVerdict
from banhammer.labeling.constants import (
    ANSWER_SOURCE_COLUMN,
    FLAGS_SCHEMA,
    IS_BOT_COMMAND_COLUMN,
    IS_CANDIDATE_COLUMN,
    LETTER_PATTERN,
    MESSAGE_ID_COLUMN,
    TEXT_COLUMN,
    AnswerSource,
)
from banhammer.labeling.errors import (
    CommandInputError,
    InvalidShareError,
    InvalidStreakError,
    JudgeAttemptsExhaustedError,
    JudgeRejectedError,
)
from banhammer.labeling.judge_client import JudgeClient, JudgeUsage

type Answer = tuple[bool | None, AnswerSource]

NOT_A_COMMAND: Answer = (False, AnswerSource.RULE)
REJECTED: Answer = (None, AnswerSource.REJECTED)
EXHAUSTED: Answer = (None, AnswerSource.EXHAUSTED)


class CommandClassifier:
    """Flags the messages that are commands for a bot.

    A message is a candidate when its text, stripped of surrounding whitespace, starts with one
    of the prefix characters followed by a letter. Only candidates go to the judge; every other
    message is flagged as no command by this rule alone.

    A candidate the judge cannot answer is flagged null, with `answer_source` `rejected` (the
    judge refused the input, e.g. it is too long) or `exhausted` (every attempt failed), and the
    run goes on. A judge that is gone, a bad key or a spent budget still stop the run, and so do
    two limits on unanswered candidates, because a judge or prompt that fails messages is not
    worth running to the end; answers already stored stay cached. Non-candidates do not break a
    run of unanswered ones, and are not counted in the share.

    - `max_consecutive_invalid` unanswered candidates in a row (`InvalidStreakError`).
    - The unanswered candidates so far are more than `max_invalid_share` of all the candidates
      of the frame (`InvalidShareError`). Candidates still to be judged can only add to the
      unanswered ones, so once this holds the share of the finished run is above the limit
      whatever the rest answers: stopping now is the failure of the end of the run, reached
      earlier, and it catches a judge that fails every other call, which never makes a streak.
      The rule needs no minimum sample, because the count is against the candidates of the whole
      frame.

    The classifier owns the judge client; `usage` reports what it cost.
    """

    def __init__(
        self,
        judge: JudgeClient,
        prompt: CommandPrompt,
        prefixes: Sequence[str],
        max_consecutive_invalid: int,
        max_invalid_share: float,
    ) -> None:
        """Take the judge client, the prompt, the prefix characters of a candidate and the limits.

        `max_consecutive_invalid` is how many candidates in a row may be left unanswered before
        the run stops, and `max_invalid_share` the largest share of all candidates that may be.
        """
        self._judge = judge
        self._prompt = prompt
        self._prefixes = list(prefixes)
        self._max_consecutive_invalid = max_consecutive_invalid
        self._max_invalid_share = max_invalid_share

    @property
    def usage(self) -> JudgeUsage:
        """What the judge cost so far, as the client reports it."""
        return self._judge.usage

    def classify(self, messages: pl.DataFrame) -> pl.DataFrame:
        """One row per message: id, `is_candidate`, `is_bot_command` and `answer_source`.

        `messages` has the columns `message_id` and `text`, with unique ids and no nulls.

        Raises:
            CommandInputError: A needed column is missing, an id repeats, or a value is null.
            InvalidStreakError: `max_consecutive_invalid` candidates in a row were left unanswered.
            InvalidShareError: The unanswered candidates are above `max_invalid_share` of all.
            BudgetExceededError: The judge budget is spent before every candidate is answered.
            JudgeError: A judge call failed; the answers received so far stay in the cache.
        """
        self._require_clean(messages)
        is_candidate = messages.select(self._is_candidate()).to_series()
        answers = self._answers(messages[TEXT_COLUMN], is_candidate)
        return pl.DataFrame(
            {
                MESSAGE_ID_COLUMN: messages[MESSAGE_ID_COLUMN],
                IS_CANDIDATE_COLUMN: is_candidate,
                IS_BOT_COMMAND_COLUMN: [answer[0] for answer in answers],
                ANSWER_SOURCE_COLUMN: [answer[1].value for answer in answers],
            },
            schema=FLAGS_SCHEMA,
        )

    def _answers(self, texts: pl.Series, is_candidate: pl.Series) -> list[Answer]:
        answers: list[Answer] = []
        candidates = int(is_candidate.sum())
        streak = invalid = 0
        for text, candidate in zip(texts, is_candidate, strict=True):
            if not candidate:
                answers.append(NOT_A_COMMAND)
                continue
            answer = self._answer(text)
            unanswered = answer[0] is None
            streak = streak + 1 if unanswered else 0
            invalid += unanswered
            self._require_within_limits(streak, invalid, candidates)
            answers.append(answer)
        return answers

    def _require_within_limits(self, streak: int, invalid: int, candidates: int) -> None:
        if streak >= self._max_consecutive_invalid:
            message = (
                f"{streak} candidates in a row were refused or failed "
                f"(labeling.max_consecutive_invalid is {self._max_consecutive_invalid}): "
                "if the judge refuses them for a known reason, such as messages longer than its "
                "context, raise labeling.max_consecutive_invalid and labeling.max_invalid_share "
                "in params.yaml (raise both if the refusals are expected) or filter those "
                "messages out of the pool; otherwise the judge, the prompt or the schema is "
                "wrong. Nothing was written, and the answers already stored stay in the cache"
            )
            raise InvalidStreakError(message)
        if invalid / candidates > self._max_invalid_share:
            message = (
                f"{invalid} of {candidates} candidates were refused or failed, above "
                f"labeling.max_invalid_share {self._max_invalid_share:g}, so the share cannot "
                "fall back under it: the judge, the prompt or the schema is wrong. Nothing was "
                "written, and the answers already stored stay in the cache"
            )
            raise InvalidShareError(message)

    @staticmethod
    def _require_clean(messages: pl.DataFrame) -> None:
        missing = {MESSAGE_ID_COLUMN, TEXT_COLUMN} - set(messages.columns)
        if missing:
            message = f"messages lack the column(s): {', '.join(sorted(missing))}"
            raise CommandInputError(message)
        nulls = sum(messages[column].null_count() for column in (MESSAGE_ID_COLUMN, TEXT_COLUMN))
        if nulls:
            message = f"messages hold {nulls} null value(s) in {MESSAGE_ID_COLUMN} or {TEXT_COLUMN}"
            raise CommandInputError(message)
        repeated = messages.height - messages[MESSAGE_ID_COLUMN].n_unique()
        if repeated:
            message = f"messages hold {repeated} repeated {MESSAGE_ID_COLUMN} value(s)"
            raise CommandInputError(message)

    def _is_candidate(self) -> pl.Expr:
        stripped = pl.col(TEXT_COLUMN).str.strip_chars()
        starts_with_prefix = stripped.str.slice(0, 1).is_in(self._prefixes)
        then_a_letter = stripped.str.slice(1, 1).str.contains(LETTER_PATTERN)
        return (starts_with_prefix & then_a_letter).alias(IS_CANDIDATE_COLUMN)

    def _answer(self, text: str) -> Answer:
        try:
            answer = self._judge.ask(self._prompt.request(text), CommandVerdict)
        except JudgeRejectedError:
            return REJECTED
        except JudgeAttemptsExhaustedError:
            return EXHAUSTED
        source = AnswerSource.CACHE if answer.from_cache else AnswerSource.JUDGE
        return answer.parsed.is_bot_command, source
