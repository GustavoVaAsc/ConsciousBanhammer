"""Stage "labeling_pilot_export": the pilot items for the annotator, drawn by Stage-1 verdict."""

import logging

import polars as pl

from banhammer.core.constants import Verdict
from banhammer.labeling.constants import (
    INCLUSION_PROBABILITY_COLUMN,
    MESSAGE_ID_COLUMN,
    PAIR_ID_COLUMN,
    SOURCE_COLUMN,
    VERDICT_COLUMN,
)
from banhammer.labeling.errors import DevDrawError, Stage1InputError
from banhammer.labeling.pair_items import evaluation_labels, unique_pairs, with_message_text
from banhammer.labeling.pair_screen import MinorPairScreen
from banhammer.labeling.pilot_items import PilotItemBuilder
from banhammer.labeling.pilot_records import PilotDevId, PilotReport, PilotStratum
from banhammer.labeling.pilot_sampler import PilotSampler
from banhammer.labeling.pilot_store import PilotStore

logger = logging.getLogger(__name__)


class PilotExportStage:
    """Draws the pilot items and the dev set, and writes what the annotator sees apart from the key.

    The annotator labels before seeing any judge output (proposal 6.3), so the export holds the
    pair id, the ruleset id and its rules, the parent and the target, and nothing else. The
    Stage-1 verdict that stratified the draw goes to a separate file, ids only. The pairs of the
    owner's dev draw (`labeling_dev_export`) are left out of the pilot and of its dev set, and so
    is every pair whose target message is the target message of one of them, so the owner's dev
    labels and the annotator's pilot never share a pair or a message. With `require_dev_draw`,
    which is the default of `params.yaml`, the stage fails when no dev draw was made, rather than
    drawing a pilot that may take a pair the owner is about to label. A pair whose message or
    parent the minors guard flags is left out before the draw, so the draw takes its replacement
    from the same verdict class and the minimum of each class holds while the class has the pairs;
    the frozen pairs and the Stage-1 labels are not touched. Nothing is written when the inputs
    do not fit together.

    The pool is the enriched one (D44). A pair of a training-only message has no test row: it is
    never tested, so it is no evaluation item and is left out of the pilot and of its dev set,
    though Stage 1 labelled it. The hidden key of each pilot item also holds the source and the
    inclusion probability of its pair, from `pair_sampling.parquet`, never shown to the annotator.
    """

    def __init__(
        self,
        sampler: PilotSampler,
        store: PilotStore,
        builder: PilotItemBuilder,
        screen: MinorPairScreen,
        *,
        require_dev_draw: bool,
    ) -> None:
        """Take the sampler, the store, the item builder, the screen and the dev draw rule."""
        self._sampler = sampler
        self._store = store
        self._builder = builder
        self._screen = screen
        self._require_dev_draw = require_dev_draw

    def run(
        self,
        labels: pl.DataFrame,
        pairs: pl.DataFrame,
        messages: pl.DataFrame,
        sampling: pl.DataFrame,
    ) -> PilotReport:
        """Draw from the Stage-1 `labels` (`pair_id` and `verdict`) and write the pilot files.

        `sampling` is `pair_sampling.parquet`: `pair_id`, `source` and `inclusion_probability`.

        Raises:
            Stage1InputError: A labelled pair is not in `pairs`, a message or a ruleset is
                missing, or a column is. The message gives counts, never an id or a text.
            Stage1InputError: also when a pair of the owner's dev draw is not in `pairs`, or a
                pair drawn for the pilot has no row in `sampling`.
            DevDrawError: The owner's dev draw is required and was not made.
        """
        items = with_message_text(unique_pairs(pairs), messages)
        self._require_known(labels, items)
        tested = evaluation_labels(labels, pairs)
        open_labels = tested.filter(~pl.col(PAIR_ID_COLUMN).is_in(self._owner_dev_pairs(items)))
        flagged = self._screen.flagged(
            items.filter(pl.col(PAIR_ID_COLUMN).is_in(open_labels[PAIR_ID_COLUMN].implode()))
        )
        drawable = open_labels.filter(~pl.col(PAIR_ID_COLUMN).is_in(flagged))
        draw = self._sampler.draw(drawable)
        chosen = draw.pilot.select(PAIR_ID_COLUMN).join(
            items, on=PAIR_ID_COLUMN, how="left", maintain_order="left"
        )
        export = [self._builder.build(record) for record in chosen.iter_rows(named=True)]
        strata = self._strata(draw.pilot, sampling)
        report = PilotReport(
            pilot=draw.pilot.height,
            dev=draw.dev.height,
            unanswered_excluded=drawable[VERDICT_COLUMN].null_count(),
            owner_dev_excluded=tested.height - open_labels.height,
            minor_excluded=len(flagged),
            training_only_excluded=labels.height - tested.height,
            classes=draw.report,
        )
        self._store.write_export(export)
        self._store.write_strata(strata)
        self._store.write_dev_ids(
            PilotDevId(pair_id=pair_id) for pair_id in draw.dev[PAIR_ID_COLUMN].sort()
        )
        self._store.write_report(report)
        logger.info(
            "pilot export: %d pilot items and %d dev pairs drawn from %d labelled pairs, "
            "%d left out for the owner's dev set, %d left out by the minors guard, "
            "%d left out as training-only",
            report.pilot,
            report.dev,
            drawable.drop_nulls(VERDICT_COLUMN).height,
            report.owner_dev_excluded,
            report.minor_excluded,
            report.training_only_excluded,
        )
        return report

    @staticmethod
    def _strata(pilot: pl.DataFrame, sampling: pl.DataFrame) -> list[PilotStratum]:
        designs = {
            pair_id: (source, probability)
            for pair_id, source, probability in sampling.select(
                PAIR_ID_COLUMN, SOURCE_COLUMN, INCLUSION_PROBABILITY_COLUMN
            ).iter_rows()
        }
        undesigned = set(pilot[PAIR_ID_COLUMN]) - designs.keys()
        if undesigned:
            message = f"{len(undesigned)} drawn pair(s) have no row in the sampling design"
            raise Stage1InputError(message)
        return sorted(
            (
                PilotStratum(
                    pair_id=pair_id,
                    stratum=Verdict(verdict),
                    source=designs[pair_id][0],
                    inclusion_probability=designs[pair_id][1],
                )
                for pair_id, verdict in pilot.iter_rows()
            ),
            key=lambda stratum: stratum.pair_id,
        )

    def _owner_dev_pairs(self, items: pl.DataFrame) -> list[str]:
        owner_dev = self._store.read_dev_draw_ids()
        if owner_dev is None:
            if self._require_dev_draw:
                message = (
                    "no dev draw of the owner was made: run labeling_dev_export first, "
                    "or restore its private files with `dvc pull`"
                )
                raise DevDrawError(message)
            return []
        drawn = items.filter(pl.col(PAIR_ID_COLUMN).is_in(list(owner_dev)))
        if drawn.height != len(owner_dev):
            missing = len(owner_dev) - drawn.height
            message = f"{missing} pair(s) of the owner's dev draw are not in the pairs"
            raise Stage1InputError(message)
        messages = drawn[MESSAGE_ID_COLUMN]
        return items.filter(pl.col(MESSAGE_ID_COLUMN).is_in(messages.to_list()))[
            PAIR_ID_COLUMN
        ].to_list()

    @staticmethod
    def _require_known(labels: pl.DataFrame, items: pl.DataFrame) -> None:
        unknown = labels.join(items.select(PAIR_ID_COLUMN), on=PAIR_ID_COLUMN, how="anti").height
        if unknown:
            message = f"{unknown} labelled pair(s) are not in the pairs"
            raise Stage1InputError(message)
