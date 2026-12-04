"""Stage "labeling_pilot_export": the pilot items for the annotator, drawn by Stage-1 verdict."""

import logging

import polars as pl

from banhammer.core.constants import Verdict
from banhammer.labeling.constants import (
    PAIR_ID_COLUMN,
    PARENT_TEXT_COLUMN,
    RULESET_ID_COLUMN,
    TEXT_COLUMN,
    VERDICT_COLUMN,
)
from banhammer.labeling.errors import Stage1InputError
from banhammer.labeling.pair_items import unique_pairs, with_message_text
from banhammer.labeling.pilot_records import (
    PilotDevId,
    PilotItem,
    PilotReport,
    PilotRule,
    PilotStratum,
)
from banhammer.labeling.pilot_sampler import PilotSampler
from banhammer.labeling.pilot_store import PilotStore
from banhammer.rules import RuleCorpus, Ruleset

logger = logging.getLogger(__name__)


class PilotExportStage:
    """Draws the pilot items and the dev set, and writes what the annotator sees apart from the key.

    The annotator labels before seeing any judge output (proposal 6.3), so the export holds the
    pair id, the ruleset id and its rules, the parent and the target, and nothing else. The
    Stage-1 verdict that stratified the draw goes to a separate file, ids only. Nothing is
    written when the inputs do not fit together.
    """

    def __init__(self, sampler: PilotSampler, store: PilotStore, corpus: RuleCorpus) -> None:
        """Take the sampler, the store and the corpus that holds the rules of every ruleset."""
        self._sampler = sampler
        self._store = store
        self._rulesets = {ruleset.ruleset_id: ruleset for ruleset in corpus.rulesets}

    def run(self, labels: pl.DataFrame, pairs: pl.DataFrame, messages: pl.DataFrame) -> PilotReport:
        """Draw from the Stage-1 `labels` (`pair_id` and `verdict`) and write the pilot files.

        Raises:
            Stage1InputError: A labelled pair is not in `pairs`, a message or a ruleset is
                missing, or a column is. The message gives counts, never an id or a text.
        """
        items = with_message_text(unique_pairs(pairs), messages)
        self._require_known(labels, items)
        draw = self._sampler.draw(labels)
        chosen = draw.pilot.select(PAIR_ID_COLUMN).join(
            items, on=PAIR_ID_COLUMN, how="left", maintain_order="left"
        )
        export = [self._item(record) for record in chosen.iter_rows(named=True)]
        strata = sorted(
            (
                PilotStratum(pair_id=pair_id, stratum=Verdict(verdict))
                for pair_id, verdict in draw.pilot.iter_rows()
            ),
            key=lambda stratum: stratum.pair_id,
        )
        report = PilotReport(
            pilot=draw.pilot.height,
            dev=draw.dev.height,
            unanswered_excluded=labels[VERDICT_COLUMN].null_count(),
            classes=draw.report,
        )
        self._store.write_export(export)
        self._store.write_strata(strata)
        self._store.write_dev_ids(
            PilotDevId(pair_id=pair_id) for pair_id in draw.dev[PAIR_ID_COLUMN].sort()
        )
        self._store.write_report(report)
        logger.info(
            "pilot export: %d pilot items and %d dev pairs drawn from %d labelled pairs",
            report.pilot,
            report.dev,
            labels.drop_nulls(VERDICT_COLUMN).height,
        )
        return report

    @staticmethod
    def _require_known(labels: pl.DataFrame, items: pl.DataFrame) -> None:
        unknown = labels.join(items.select(PAIR_ID_COLUMN), on=PAIR_ID_COLUMN, how="anti").height
        if unknown:
            message = f"{unknown} labelled pair(s) are not in the pairs"
            raise Stage1InputError(message)

    def _item(self, record: dict[str, object]) -> PilotItem:
        ruleset = self._ruleset(str(record[RULESET_ID_COLUMN]))
        return PilotItem(
            pair_id=str(record[PAIR_ID_COLUMN]),
            ruleset_id=ruleset.ruleset_id,
            rules=tuple(
                PilotRule(
                    rule_id=rule.rule_id,
                    text=rule.text,
                    scope=rule.scope,
                    exceptions=rule.exceptions,
                    sanction_hint=rule.sanction_hint,
                    discretion_flag=rule.discretion_flag,
                )
                for rule in ruleset.rules
            ),
            parent=None if record[PARENT_TEXT_COLUMN] is None else str(record[PARENT_TEXT_COLUMN]),
            message=str(record[TEXT_COLUMN]),
        )

    def _ruleset(self, ruleset_id: str) -> Ruleset:
        try:
            return self._rulesets[ruleset_id]
        except KeyError:
            message = "a drawn pair names a ruleset that is not in the corpus"
            raise Stage1InputError(message) from None
