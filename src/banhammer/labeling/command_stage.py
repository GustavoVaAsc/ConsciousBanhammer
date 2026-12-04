"""Stage "commands": flag the bot commands of the message pool."""

import logging

import polars as pl

from banhammer.labeling.command_classifier import CommandClassifier
from banhammer.labeling.command_invocation import InvocationStripper
from banhammer.labeling.command_manifest import CommandManifest, CommandProvenance
from banhammer.labeling.command_sampler import CommandSampler
from banhammer.labeling.command_store import CommandStore
from banhammer.labeling.constants import (
    ANSWER_SOURCE_COLUMN,
    COMMAND_CLASS_COLUMN,
    COMMAND_PROMPT_VERSION,
    IS_CANDIDATE_COLUMN,
    AnswerSource,
    CommandClass,
)

logger = logging.getLogger(__name__)


class CommandStage:
    """Classifies the messages and writes the flags, the stripped texts, the manifest, the sample.

    The texts file holds, for each `command_with_content` message, the text after its bot
    invocation (D39) and the invocation itself, and the stages after it read that text in place
    of the pool's. A message with no text left is flagged `command_only` instead, keeping its
    answer source. The hand-check sample is drawn from the unstripped text on purpose: the
    person checking the judge must see the whole message the judge saw.

    Nothing is written until every candidate is answered, so a stop on the budget or a judge
    failure leaves no half-made flags; the calls already paid for are in the call cache, and the
    next run picks them up. The same holds when the classifier stops on unanswered candidates:
    `max_consecutive_invalid` in a row (`InvalidStreakError`) or more than
    `labeling.max_invalid_share` of all candidates (`InvalidShareError`, raised as soon as the
    share cannot fall back under the limit). The manifest is written last, so its presence means
    the flags and the sample were written in full.
    """

    def __init__(
        self,
        classifier: CommandClassifier,
        sampler: CommandSampler,
        store: CommandStore,
        provenance: CommandProvenance,
        stripper: InvocationStripper,
    ) -> None:
        """Take the classifier, the sampler, the output store, the parameters and the stripper."""
        self._classifier = classifier
        self._sampler = sampler
        self._store = store
        self._provenance = provenance
        self._stripper = stripper

    def run(self, messages: pl.DataFrame) -> CommandManifest:
        """Flag `messages` (columns `message_id` and `text`) and write the artifacts."""
        stripped = self._stripper.strip(messages, self._classifier.classify(messages))
        flags = stripped.flags
        sample = self._sampler.draw(messages, flags)
        usage = self._classifier.usage
        manifest = CommandManifest(
            judge=self._provenance.judge,
            labeling=self._provenance.labeling,
            prompt_version=COMMAND_PROMPT_VERSION,
            messages=flags.height,
            candidates=int(flags[IS_CANDIDATE_COLUMN].sum()),
            candidates_command_only=self._count_class(flags, CommandClass.COMMAND_ONLY),
            candidates_command_with_content=self._count_class(
                flags, CommandClass.COMMAND_WITH_CONTENT
            ),
            candidates_not_command=self._count_class(flags, CommandClass.NOT_COMMAND),
            candidates_emptied=stripped.emptied,
            answered_from_cache=self._count(flags, AnswerSource.CACHE),
            answered_by_judge=self._count(flags, AnswerSource.JUDGE),
            invalid_rejected=self._count(flags, AnswerSource.REJECTED),
            invalid_exhausted=self._count(flags, AnswerSource.EXHAUSTED),
            sample_rows=sample.height,
            cache_calls_total=usage.cache_calls_total,
            calls_this_run=usage.calls_this_run,
            transient_failures_this_run=usage.transient_failures,
        )
        self._store.write_flags(flags)
        self._store.write_texts(stripped.texts)
        self._store.write_sample(sample)
        self._store.write_manifest(manifest)
        logger.info(
            "command filter: %d messages, %d candidates (%d command only, %d with content, "
            "%d not a command), %d judged, %d cached, %d refused, %d failed, %d emptied",
            manifest.messages,
            manifest.candidates,
            manifest.candidates_command_only,
            manifest.candidates_command_with_content,
            manifest.candidates_not_command,
            manifest.answered_by_judge,
            manifest.answered_from_cache,
            manifest.invalid_rejected,
            manifest.invalid_exhausted,
            manifest.candidates_emptied,
        )
        return manifest

    @staticmethod
    def _count(flags: pl.DataFrame, source: AnswerSource) -> int:
        return int((flags[ANSWER_SOURCE_COLUMN] == source.value).sum())

    @staticmethod
    def _count_class(flags: pl.DataFrame, command_class: CommandClass) -> int:
        candidates = flags.filter(pl.col(IS_CANDIDATE_COLUMN))
        return int((candidates[COMMAND_CLASS_COLUMN] == command_class.value).sum())
