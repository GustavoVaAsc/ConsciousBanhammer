"""Stage "commands": flag the bot commands of the message pool."""

import logging

import polars as pl

from banhammer.labeling.command_classifier import CommandClassifier
from banhammer.labeling.command_manifest import CommandManifest, CommandProvenance
from banhammer.labeling.command_sampler import CommandSampler
from banhammer.labeling.command_store import CommandStore
from banhammer.labeling.constants import (
    ANSWER_SOURCE_COLUMN,
    COMMAND_PROMPT_VERSION,
    IS_BOT_COMMAND_COLUMN,
    IS_CANDIDATE_COLUMN,
    AnswerSource,
)
from banhammer.labeling.errors import InvalidShareError
from banhammer.labeling.judge_client import JudgeClient

logger = logging.getLogger(__name__)


class CommandStage:
    """Classifies the messages and writes the flags, the manifest and the hand-check sample.

    Nothing is written until every candidate is answered, so a stop on the budget or a judge
    failure leaves no half-made flags; the calls already paid for are in the call cache, and the
    next run picks them up. The same holds when `max_consecutive_invalid` candidates in a row go
    unanswered (`InvalidStreakError`). It also writes nothing, and raises `InvalidShareError`,
    when the candidates left unanswered exceed `labeling.max_invalid_share` of all candidates (the
    judge, prompt or schema is then more likely wrong than the messages). The manifest is written
    last, so its presence means the flags and the sample were written in full.
    """

    def __init__(
        self,
        classifier: CommandClassifier,
        sampler: CommandSampler,
        store: CommandStore,
        judge: JudgeClient,
        provenance: CommandProvenance,
    ) -> None:
        """Take the classifier, the sampler, the output store, the judge and the parameters.

        `judge` is the client the classifier uses; the stage reads its usage for the manifest.
        """
        self._classifier = classifier
        self._sampler = sampler
        self._store = store
        self._judge = judge
        self._provenance = provenance

    def run(self, messages: pl.DataFrame) -> CommandManifest:
        """Flag `messages` (columns `message_id` and `text`) and write the artifacts."""
        flags = self._classifier.classify(messages)
        sample = self._sampler.draw(messages, flags)
        usage = self._judge.usage
        manifest = CommandManifest(
            judge=self._provenance.judge,
            labeling=self._provenance.labeling,
            prompt_version=COMMAND_PROMPT_VERSION,
            messages=flags.height,
            candidates=int(flags[IS_CANDIDATE_COLUMN].sum()),
            bot_commands=int(flags[IS_BOT_COMMAND_COLUMN].sum()),
            answered_from_cache=self._count(flags, AnswerSource.CACHE),
            answered_by_judge=self._count(flags, AnswerSource.JUDGE),
            invalid_rejected=self._count(flags, AnswerSource.REJECTED),
            invalid_exhausted=self._count(flags, AnswerSource.EXHAUSTED),
            sample_rows=sample.height,
            cache_calls_total=usage.cache_calls_total,
            calls_this_run=usage.calls_this_run,
            transient_failures_this_run=usage.transient_failures,
        )
        self._require_few_invalid(manifest)
        self._store.write_flags(flags)
        self._store.write_sample(sample)
        self._store.write_manifest(manifest)
        logger.info(
            "command filter: %d messages, %d candidates, %d bot commands, %d judged, %d cached, "
            "%d refused, %d failed",
            manifest.messages,
            manifest.candidates,
            manifest.bot_commands,
            manifest.answered_by_judge,
            manifest.answered_from_cache,
            manifest.invalid_rejected,
            manifest.invalid_exhausted,
        )
        return manifest

    def _require_few_invalid(self, manifest: CommandManifest) -> None:
        invalid = manifest.invalid_rejected + manifest.invalid_exhausted
        limit = self._provenance.labeling.max_invalid_share
        if manifest.candidates and invalid / manifest.candidates > limit:
            message = (
                f"{invalid} of {manifest.candidates} candidates were refused or failed "
                f"({manifest.invalid_rejected} refused, {manifest.invalid_exhausted} failed), "
                f"above labeling.max_invalid_share {limit:g}: the judge, the prompt or the schema "
                "is wrong; nothing was written, and the calls made are kept in the cache"
            )
            raise InvalidShareError(message)

    @staticmethod
    def _count(flags: pl.DataFrame, source: AnswerSource) -> int:
        return int((flags[ANSWER_SOURCE_COLUMN] == source.value).sum())
