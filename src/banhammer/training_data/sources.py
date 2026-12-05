"""Reads the artifacts one build needs, each through the store that owns it."""

from dataclasses import dataclass
from pathlib import Path

from banhammer.core.records import HumanLabelReader
from banhammer.labeling import (
    DEV_HUMAN_LABELS_FILE_NAME,
    CommandStore,
    DevDrawFile,
    PoolMessages,
    StepBLabellingStore,
    SyntheticStore,
)
from banhammer.messages import MessageStore
from banhammer.pairing import EnrichmentStore, PairingStore
from banhammer.rules import RulesStore
from banhammer.training_data.builder import BuildInputs
from banhammer.training_data.constants import Column
from banhammer.training_data.errors import TrainingDataBuildError
from banhammer.training_data.synthetic_extras import extras_of


@dataclass(frozen=True)
class SourceLocations:
    """The directories of the artifacts one build reads.

    `enriched_dir` holds the enriched pool (messages, partitions, pairs and sampling design),
    `frozen_commands_dir` and `mined_commands_dir` the stripped texts of the kept bot commands,
    `rules_dir` the rules, `stepb_dir` the Step-B labels, `synthetic_dir` the synthetic examples
    the hosted panel kept and `draw_dir` the git-tracked files of the owner's dev draw and dev
    labels.
    """

    enriched_dir: Path
    frozen_commands_dir: Path
    mined_commands_dir: Path
    rules_dir: Path
    stepb_dir: Path
    synthetic_dir: Path
    draw_dir: Path


class TrainingDataSources:
    """Reads the pairs, the sampling design, the texts, the rules and the labels of a build."""

    def __init__(self, locations: SourceLocations) -> None:
        """Remember where the artifacts are; nothing is read until `read`."""
        self._locations = locations

    def read(self) -> BuildInputs:
        """Every input of one build, each validated by its own store.

        Raises:
            TrainingDataBuildError: The owner's dev draw does not exist, so there is no way to
                keep its messages out of training.
            SyntheticExampleError: The file of kept synthetic examples is missing or invalid
                (it may be empty).
        """
        where = self._locations
        pairing = PairingStore(where.enriched_dir)
        draw = DevDrawFile(where.draw_dir).read()
        if draw is None:
            message = (
                f"{where.draw_dir}: the owner's dev draw does not exist, so it cannot be held out"
            )
            raise TrainingDataBuildError(message)
        pairs = pairing.read_pairs()
        return BuildInputs(
            pairs=pairs,
            sampling=EnrichmentStore(where.enriched_dir).read_pair_sampling(),
            messages=PoolMessages(
                MessageStore(where.enriched_dir),
                CommandStore(where.frozen_commands_dir),
                CommandStore(where.mined_commands_dir),
            ).read(set(pairs[Column.MESSAGE_ID])),
            channels=pairing.read_message_partitions().select(Column.MESSAGE_ID, Column.CHANNEL_ID),
            rulesets=RulesStore(where.rules_dir).read_corpus().rulesets,
            labels=StepBLabellingStore(where.stepb_dir).read_labels(),
            human=HumanLabelReader().read_resolved(where.draw_dir / DEV_HUMAN_LABELS_FILE_NAME),
            dev_pair_ids=frozenset(draw),
            extras=extras_of(SyntheticStore(where.synthetic_dir).read_kept()),
        )
