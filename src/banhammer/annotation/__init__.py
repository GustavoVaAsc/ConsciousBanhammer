"""S4 annotation: a local Gradio app to label message pairs by hand (D23, amended 2026-12-03).

`annotation` imports `core` and, through its public exports, `labeling` (the `PilotItem` it
shows). The pure logic (item file, queue, resume, form validation, append-only log, session) is
free of Gradio; only `gradio_view` imports it, and only `label_app` imports `gradio_view`, so
nothing else here needs Gradio installed. The record it writes, `HumanVerdictLabel`, lives in
`core` because `labeling` reads it and cannot import `annotation`.
"""

from banhammer.annotation.arguments import AppArguments
from banhammer.annotation.errors import (
    AnnotationError,
    InvalidLabelFormError,
    ItemFileError,
    LabelFileMismatchError,
    LabelWriteError,
    OutputPathError,
    SaveRefusedError,
    StaleItemError,
)
from banhammer.annotation.item_file import read_items
from banhammer.annotation.item_queue import ItemQueue
from banhammer.annotation.item_view import ItemView, render_item
from banhammer.annotation.label_form import LabelBuilder, LabelForm
from banhammer.annotation.label_log import LabelLog
from banhammer.annotation.session import AnnotationSession

__all__ = [
    "AnnotationError",
    "AnnotationSession",
    "AppArguments",
    "InvalidLabelFormError",
    "ItemFileError",
    "ItemQueue",
    "ItemView",
    "LabelBuilder",
    "LabelFileMismatchError",
    "LabelForm",
    "LabelLog",
    "LabelWriteError",
    "OutputPathError",
    "SaveRefusedError",
    "StaleItemError",
    "read_items",
    "render_item",
]
