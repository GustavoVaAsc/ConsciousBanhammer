"""The Gradio page of the labelling app: the one module that imports Gradio.

It only places what `AnnotationSession` provides and forwards the form back. Texts go into
plain text boxes, never into markup, so a message cannot load a remote image or link. The
server accepts only the loopback host names, refuses a foreign `Origin`, asks for a login
(a per-run token), serves no files from the working directory, and keeps its event endpoints
private.
"""

from collections.abc import Sequence
from pathlib import Path

import gradio as gr
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from banhammer.annotation.constants import (
    ACTION_ID,
    ALLOWED_HOSTS,
    APP_TITLE,
    CACHE_DELETE_SECONDS,
    CANNOT_JUDGE_INFO,
    CANNOT_JUDGE_LABEL,
    FINISHED_TEXT,
    KEPT_TEXT,
    LOOPBACK_HOST,
    MAX_FILE_SIZE,
    MESSAGE_LINES,
    PARENT_LINES,
    RULESET_LINES,
    VERDICT_REFERENCE,
)
from banhammer.annotation.errors import SaveRefusedError, StaleItemError
from banhammer.annotation.item_view import ItemView
from banhammer.annotation.label_form import LabelForm
from banhammer.annotation.origin_guard import OriginGuard
from banhammer.annotation.session import AnnotationSession
from banhammer.core.constants import SEVERITIES, Verdict


class LabelPage:
    """Builds the labelling page over a session and serves it on the loopback address only."""

    def __init__(self, session: AnnotationSession, rule_numbers: Sequence[int]) -> None:
        """Take the session the page drives and the rule numbers its dropdowns offer.

        The numbers are fixed at build time, because Gradio checks a submitted choice against the
        choices the page was built with: the largest ruleset of the item file decides them.
        """
        self._session = session
        self._rule_numbers = list(rule_numbers)
        self._page, self._width = self._build()

    def serve(self, port: int, credentials: tuple[str, str]) -> None:
        """Launch the page on `127.0.0.1:port` behind the login `credentials`.

        No share link, no run history, no analytics, no footer, no monitoring page and no
        server-side rendering; the working directory is blocked from file serving, uploads are
        capped, the `Host` must be a loopback name and a foreign `Origin` gets 403.
        """
        self._page.queue(default_concurrency_limit=1)
        self._page.launch(
            server_name=LOOPBACK_HOST,
            server_port=port,
            share=False,
            footer_links=[],
            run_history=False,
            inbrowser=False,
            auth=credentials,
            app_kwargs={
                "middleware": [
                    Middleware(TrustedHostMiddleware, allowed_hosts=list(ALLOWED_HOSTS)),
                    Middleware(OriginGuard),
                ]
            },
            blocked_paths=[str(Path.cwd().resolve())],
            max_file_size=MAX_FILE_SIZE,
            enable_monitoring=False,
            ssr_mode=False,
        )

    def _build(self) -> tuple[gr.Blocks, int]:
        page = gr.Blocks(
            title=APP_TITLE, analytics_enabled=False, delete_cache=CACHE_DELETE_SECONDS
        )
        with page:
            progress = gr.Markdown()
            with gr.Accordion("Verdict Standard: short reference", open=False):
                gr.Markdown(VERDICT_REFERENCE)
            ruleset = gr.Textbox(label="Ruleset", lines=RULESET_LINES, interactive=False)
            parent = gr.Textbox(label="Parent", lines=PARENT_LINES, interactive=False)
            message = gr.Textbox(label="Message", lines=MESSAGE_LINES, interactive=False)
            invocation = gr.Textbox(show_label=False, interactive=False, visible=False)
            verdict = gr.Radio([v.value for v in Verdict], label="Verdict")
            severity = gr.Radio(list(SEVERITIES), label="Severity")
            primary = gr.Dropdown(self._rule_numbers, label="Primary rule")
            others = gr.CheckboxGroup(self._rule_numbers, label="Other rules broken")
            discretion = gr.Checkbox(label="discretion_used")
            cannot_judge = gr.Checkbox(label=CANNOT_JUDGE_LABEL, info=CANNOT_JUDGE_INFO)
            status = gr.Markdown()
            shown = gr.State("")
            save = gr.Button("Save", variant="primary")
            back = gr.Button("Back")
            keep = gr.Button("Keep as it is")
            form = [verdict, severity, primary, others, discretion, cannot_judge, shown]
            screen = [progress, ruleset, parent, message, invocation, *form[:-1], status, shown]
            verdict.input(
                self._verdict_changed,
                verdict,
                [severity, primary, others],
                api_visibility="private",
            )
            save.click(
                self._save,
                form,
                screen,
                concurrency_limit=1,
                concurrency_id=ACTION_ID,
                api_visibility="private",
            )
            back.click(
                self._back,
                shown,
                screen,
                concurrency_limit=1,
                concurrency_id=ACTION_ID,
                api_visibility="private",
            )
            keep.click(
                self._keep,
                shown,
                screen,
                concurrency_limit=1,
                concurrency_id=ACTION_ID,
                api_visibility="private",
            )
            page.load(self._show, None, screen, api_visibility="private")
        return page, len(screen)

    @staticmethod
    def _allowed_severities(verdict: str | None) -> list[int]:
        if verdict is None:
            return list(SEVERITIES)
        return sorted(Verdict(verdict).valid_severities)

    def _severity_choices(self, verdict: str | None) -> gr.Radio:
        return gr.Radio(choices=self._allowed_severities(verdict), value=None)

    def _verdict_changed(self, verdict: str | None) -> tuple[gr.Radio, object, object]:
        """Narrow the severities to the verdict's, and clear the rules when it is V0.

        V0 cites no rule, so a change to V0 empties the primary dropdown and the other rules;
        a dropdown has no empty choice, so without this a rule chosen earlier could not be
        removed. Any other verdict leaves the rules as they are.
        """
        severity = self._severity_choices(verdict)
        if verdict == Verdict.V0.value:
            return severity, gr.Dropdown(value=None), gr.CheckboxGroup(value=[])
        return severity, gr.skip(), gr.skip()

    def _show(self, status: str = "") -> tuple[object, ...]:
        done, total = self._session.progress
        progress = f"{done} of {total} items have a record."
        view = self._session.view
        if view is None:
            finished = f"{status}\n\n{FINISHED_TEXT}" if status else FINISHED_TEXT
            return (
                progress,
                "",
                "",
                "",
                self._invocation_cell(None),
                None,
                None,
                None,
                [],
                False,
                False,
                finished,
                "",
            )
        return self._item_screen(progress, view, status)

    def _item_screen(self, progress: str, view: ItemView, status: str) -> tuple[object, ...]:
        prefill = view.prefill
        if prefill is None:
            prefill = LabelForm(
                verdict=None,
                severity=None,
                primary_rule=None,
                other_rules=(),
                discretion_used=False,
                cannot_judge=False,
            )
        return (
            progress,
            view.ruleset_text,
            view.parent_text,
            view.message_text,
            self._invocation_cell(view.invocation_line),
            prefill.verdict,
            gr.Radio(choices=self._allowed_severities(prefill.verdict), value=prefill.severity),
            prefill.primary_rule,
            list(prefill.other_rules),
            prefill.discretion_used,
            prefill.cannot_judge,
            status,
            view.pair_id,
        )

    @staticmethod
    def _invocation_cell(line: str | None) -> gr.Textbox:
        return gr.Textbox(value="" if line is None else line, visible=line is not None)

    def _refused(self, error: SaveRefusedError) -> tuple[object, ...]:
        if isinstance(error, StaleItemError):
            return self._show(str(error))
        return (*(gr.skip() for _ in range(self._width - 2)), str(error), gr.skip())

    # https://www.gradio.app/docs/gradio/button: click passes one positional argument per input
    def _save(  # noqa: PLR0913, PLR0917
        self,
        verdict: str | None,
        severity: int | None,
        primary: int | None,
        others: list[int],
        discretion: bool,
        cannot_judge: bool,
        shown_id: str,
    ) -> tuple[object, ...]:
        form = LabelForm(
            verdict=verdict,
            severity=severity,
            primary_rule=primary,
            other_rules=tuple(others),
            discretion_used=discretion,
            cannot_judge=cannot_judge,
        )
        try:
            self._session.submit(form, shown_id)
        except SaveRefusedError as error:
            return self._refused(error)
        return self._show()

    def _back(self, shown_id: str) -> tuple[object, ...]:
        try:
            self._session.go_back(shown_id)
        except SaveRefusedError as error:
            return self._refused(error)
        return self._show()

    def _keep(self, shown_id: str) -> tuple[object, ...]:
        try:
            kept = self._session.keep_as_is(shown_id)
        except SaveRefusedError as error:
            return self._refused(error)
        return self._show(KEPT_TEXT if kept else "")
