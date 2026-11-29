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
    InvalidStreakError,
    JudgeAttemptsExhaustedError,
    JudgeRejectedError,
)
from banhammer.labeling.judge_client import JudgeClient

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
    `max_consecutive_invalid` unanswered candidates in a row, because a judge or prompt that
    fails every message is not worth running to the end; answers already stored stay cached.
    Non-candidates do not break a run of unanswered ones.
    """

    def __init__(
        self,
        judge: JudgeClient,
        prompt: CommandPrompt,
        prefixes: Sequence[str],
        max_consecutive_invalid: int,
    ) -> None:
        """Take the judge client, the prompt and the prefix characters of a candidate.

        `max_consecutive_invalid` is how many candidates in a row may be left unanswered before
        the run stops.
        """
        self._judge = judge
        self._prompt = prompt
        self._prefixes = list(prefixes)
        self._max_consecutive_invalid = max_consecutive_invalid

    def classify(self, messages: pl.DataFrame) -> pl.DataFrame:
        """One row per message: id, `is_candidate`, `is_bot_command` and `answer_source`.

        `messages` has the columns `message_id` and `text`, with unique ids and no nulls.

        Raises:
            CommandInputError: A needed column is missing, an id repeats, or a value is null.
            InvalidStreakError: `max_consecutive_invalid` candidates in a row were left unanswered.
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
        streak = 0
        for text, candidate in zip(texts, is_candidate, strict=True):
            if not candidate:
                answers.append(NOT_A_COMMAND)
                continue
            answer = self._answer(text)
            streak = streak + 1 if answer[0] is None else 0
            if streak >= self._max_consecutive_invalid:
                message = (
                    f"{streak} candidates in a row were refused or failed "
                    f"(labeling.max_consecutive_invalid is {self._max_consecutive_invalid}): "
                    "the judge, the prompt or the schema is wrong; nothing was written, and "
                    "the answers already stored stay in the cache"
                )
                raise InvalidStreakError(message)
            answers.append(answer)
        return answers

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
