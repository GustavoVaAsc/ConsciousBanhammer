"""The pairs whose message or parent a model's window cut: ids and what was cut, never text."""

from banhammer.models.records import ModelsRecord


class TruncatedPair(ModelsRecord):
    """One row that lost text to the window: its pair id, its role and what was cut.

    `role` is `train`, `validation` or `test`. `parent_cut` is true when the parent was shortened
    or dropped for any reason (its token budget or the window).

    `parent_cut` is specific to the model that wrote the file: the two models have different
    parent budgets and windows. Only `message_cut` is comparable across models, so a joint
    "neither model cut" comparison uses `message_cut` alone.
    """

    pair_id: str
    role: str
    message_cut: bool
    parent_cut: bool


class TruncatedPairs(ModelsRecord):
    """The rows of a fold or of an all-data run that lost text, for one model.

    Private, like every file of the run: it holds pair ids, which link to the message pool. The
    files of two models join on `pair_id`, so a report can compare them on the pairs neither cut.
    """

    pairs: tuple[TruncatedPair, ...]
