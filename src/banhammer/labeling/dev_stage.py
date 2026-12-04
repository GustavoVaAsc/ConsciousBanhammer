"""Stage "labeling_dev_export": the pairs the owner labels to tune the hit detector (D43)."""

import logging

import polars as pl

from banhammer.labeling.constants import PAIR_ID_COLUMN, VERDICT_COLUMN
from banhammer.labeling.dev_draw_file import DevDrawFile
from banhammer.labeling.dev_records import DevReport, DevStratum
from banhammer.labeling.dev_sampler import DevSampler
from banhammer.labeling.errors import DevDrawError, Stage1InputError
from banhammer.labeling.pair_items import evaluation_labels, unique_pairs, with_message_text
from banhammer.labeling.pair_screen import MinorPairScreen
from banhammer.labeling.pilot_items import PilotItemBuilder
from banhammer.labeling.pilot_store import PilotStore

logger = logging.getLogger(__name__)


class DevExportStage:
    """Draws the owner's dev pairs and writes what the owner sees apart from the key.

    The draw is frozen once made (`DevSampler`): a rerun keeps the pairs already drawn, with the
    half each came from, and draws only the shortfall, so the export holds the pairs the owner
    has already seen first, in the same order, followed by any new ones.

    Two files hold the draw. The private `dev_ids.jsonl` (a DVC out) holds each pair id with its
    half, the hidden key, and is the richer record. The git-tracked `dev_draw.jsonl`
    (`DevDrawFile`) holds the ids only, sorted, so it reveals no half; it is only a guard against
    drawing again. While it exists the stage never draws from scratch. The private ids may equal
    the tracked ones or be more (a crash between the two writes, or an older tracked file
    checked out): the tracked file is then rewritten from the private ids. If the private draw is
    missing or holds fewer ids, the run stops with `DevDrawError` and says to restore it with
    `dvc pull` or `dvc checkout labeling_dev_export`, since the halves are never guessed; if
    neither set contains the other it stops and names both ways to recover. A first draw has
    neither file. A run writes the private ids and halves first, then the tracked ids, then the
    export and the report, and the export holds exactly the kept ids and the new ones.

    The owner labels these pairs blind, as the annotator does the pilot, so the export holds the
    same items (`PilotItem`) and nothing of the judge. The pilot export reads the private ids to
    leave these pairs out. The draw works on whatever Stage 1 has labelled so far, so it can be
    made after a partial run (`stage1.pair_limit`). A pair whose message or parent the minors
    guard flags is never newly drawn. One that an earlier draw already holds keeps its records,
    since the draw is frozen, but is left out of the exported items, and is counted in the report.
    Nothing is written when the inputs do not fit together.

    The pool is the enriched one (D44), and the frozen draw is all frozen pairs, which it still
    holds, so a rerun keeps them and draws only the shortfall. A pair of a training-only message
    has no test row, is never tested and so is never drawn, though Stage 1 labelled it.
    """

    def __init__(
        self,
        sampler: DevSampler,
        store: PilotStore,
        builder: PilotItemBuilder,
        draw_file: DevDrawFile,
        screen: MinorPairScreen,
    ) -> None:
        """Take the sampler, the store, the item builder, the tracked draw and the screen."""
        self._sampler = sampler
        self._store = store
        self._builder = builder
        self._draw_file = draw_file
        self._screen = screen

    def run(self, labels: pl.DataFrame, pairs: pl.DataFrame, messages: pl.DataFrame) -> DevReport:
        """Draw from the Stage-1 `labels` (`pair_id`, `verdict`, `hit_rules`) and write the files.

        Raises:
            Stage1InputError: A labelled pair is not in `pairs`, a message or a ruleset is
                missing, or a column is. The message gives counts, never an id or a text.
        """
        items = with_message_text(unique_pairs(pairs), messages)
        unknown = labels.join(items.select(PAIR_ID_COLUMN), on=PAIR_ID_COLUMN, how="anti").height
        if unknown:
            message = f"{unknown} labelled pair(s) are not in the pairs"
            raise Stage1InputError(message)
        tested = evaluation_labels(labels, pairs)
        frozen = self._frozen_draw()
        lost = {stratum.pair_id for stratum in frozen} - set(items[PAIR_ID_COLUMN])
        if lost:
            message = f"{len(lost)} pair(s) of the owner's dev draw are not in the pairs"
            raise Stage1InputError(message)
        flagged = set(self._flagged(items, tested, frozen))
        open_labels = tested.filter(~pl.col(PAIR_ID_COLUMN).is_in(list(flagged)))
        draw = self._sampler.draw(open_labels, frozen)
        shown = [pair_id for pair_id in draw.pair_ids if pair_id not in flagged]
        withheld = len(draw.pair_ids) - len(shown)
        unanswered = tested[VERDICT_COLUMN].null_count()
        report = draw.report.model_copy(
            update={
                "labelled_pairs": tested.height - unanswered,
                "unanswered_excluded": unanswered,
                "minor_excluded": len(flagged) - withheld,
                "minor_withheld": withheld,
                "training_only_excluded": labels.height - tested.height,
            }
        )
        chosen = pl.DataFrame({PAIR_ID_COLUMN: shown}, schema={PAIR_ID_COLUMN: pl.String})
        export = [
            self._builder.build(record)
            for record in chosen.join(
                items, on=PAIR_ID_COLUMN, how="left", maintain_order="left"
            ).iter_rows(named=True)
        ]
        strata = [
            DevStratum(pair_id=pair_id, source=draw.sources[pair_id]) for pair_id in draw.pair_ids
        ]
        self._store.write_dev_draw(strata)
        self._draw_file.write(stratum.pair_id for stratum in strata)
        self._store.write_dev_items(export)
        self._store.write_dev_report(report)
        logger.info(
            "dev export: %d pairs (%d uniform, %d with a hit), %d kept and %d added, "
            "from %d labelled pairs, %d left out by the minors guard, %d withheld from the export",
            len(draw.pair_ids),
            draw.report.uniform,
            draw.report.hit,
            draw.report.kept,
            draw.report.added,
            draw.report.labelled_pairs,
            report.minor_excluded,
            report.minor_withheld,
        )
        if draw.report.hit_short:
            logger.warning(
                "dev export: only %d pairs with a hit were left for the hit half", draw.report.hit
            )
        return report

    def _flagged(
        self, items: pl.DataFrame, labels: pl.DataFrame, frozen: tuple[DevStratum, ...]
    ) -> list[str]:
        screened = {*labels[PAIR_ID_COLUMN], *(stratum.pair_id for stratum in frozen)}
        return self._screen.flagged(items.filter(pl.col(PAIR_ID_COLUMN).is_in(list(screened))))

    def _frozen_draw(self) -> tuple[DevStratum, ...]:
        tracked = self._draw_file.read()
        private = self._store.read_dev_draw()
        if tracked is None:
            return private or ()
        drawn = {stratum.pair_id for stratum in private or ()}
        if drawn >= set(tracked):
            return private or ()
        if drawn < set(tracked):
            message = (
                f"the private dev draw is {'missing' if private is None else 'short'}: it holds "
                f"{len(drawn)} of the {len(tracked)} pair ids of the tracked dev_draw.jsonl, and "
                "it holds the hidden halves, which cannot be guessed or drawn again. Restore it "
                "with `dvc pull` or `dvc checkout labeling_dev_export`"
            )
            raise DevDrawError(message)
        message = (
            f"the private dev draw and the tracked dev_draw.jsonl disagree: neither holds all "
            f"the pair ids of the other ({len(drawn - set(tracked))} only in the private draw, "
            f"{len(set(tracked) - drawn)} only in the tracked file). Restore the private draw "
            "with `dvc pull` or `dvc checkout labeling_dev_export`, or the tracked file with "
            "`git checkout -- review/messages/dev_draw.jsonl`, whichever is the older copy"
        )
        raise DevDrawError(message)
