# annotation

`annotation` is the local app in which the owner labels message pairs by hand (S4; D23, amended
2026-12-03: Gradio for message labels instead of Label Studio). It is not a DVC stage. The labels
it writes are the human side of the calibration gate (proposal 6.2) and the gold labels.

The package sits in a layer of its own above the pipeline subpackages: it imports `core` and, through
its public export, `labeling` (`PilotItem`, the format of the item file). `labeling` reads the labels
it writes through `core.records` (`HumanVerdictLabel`, `HumanLabelReader`), and cannot import
`annotation`.

## Contents

- [Running it](#running-it)
- [What the owner sets](#what-the-owner-sets)
- [Files](#files)
- [Modules](#modules)
- [Privacy and safety notes](#privacy-and-safety-notes)
- [Running the tests](#running-the-tests)
- [Known limitations](#known-limitations)

## Running it

```
uv run python -m banhammer.annotation.label_app \
    --items review/messages/pilot/pilot_export.jsonl \
    --output review/messages/pilot_human_labels.jsonl \
    --annotator <pseudonym> [--port 7860]
```

The program prints a login once on the console: user `annotator` and a random password made for this
run. Open `http://127.0.0.1:7860` (or `http://localhost:7860`) and sign in with it. On the GPU box,
forward the port over SSH (`ssh -L 7860:127.0.0.1:7860 <box>`) and open `http://localhost:7860`.
The password is neither logged nor written anywhere, so a restart makes a new one.

The paths and the name are choices of one session, so they are arguments and not `params.yaml`
keys (H7). `--annotator` is a pseudonym, `^[a-z0-9_-]{1,32}$`: it is stored in every record of a file
that git tracks, so use no real name or e-mail address. Use one label file per item file: a label
file with a pair id that the item file lacks is refused at start.

Stop it with Ctrl-C at any time: every saved label is already on disk. Start it again with the same
arguments to resume at the first item without a record.

## What the owner sets

- the verdict V0 to V3;
- the severity, offered only from the D7 grid (V0: 0; V1: 1 or 2; V2 and V3: 1 to 3);
- the primary rule and the other rules broken. The rules of the ruleset are numbered on the page;
  the record stores their ids, primary first. V0 cites none, any other verdict at least one;
- `discretion_used`;
- **Can't judge**, only for broken text, a language the annotator cannot read, or context the item
  lacks. It records no label (`skipped` true, no verdict) and is refused when any other field is set.
  Doubt is not a reason: the Verdict Standard (section 4) labels it V0 with `discretion_used`, and
  that label counts. The page says so beside the checkbox and in the reference box.

**Skip semantics.** A can't-judge record counts as dealt with, so a resume does not ask for it
again, and the calibration gate excludes exactly the records with `skipped` true. It does not
exclude anything else: every other record, V0 with discretion included, is a label.

Save validates the form before writing and says what to fix. **Back** reopens the labelled item
before the current one (the history is in item-file order), one step per click and all the way to the first, can't-judge items included,
with its record in the form. Saving a reopened item appends a new record that supersedes the old one
and moves one item later; the history order does not change. **Keep as it is** leaves a reopened item
as it is, appends nothing and moves one item later. After the last labelled item the walk is at the
first item without a record. One lock serialises the saves, backs and keeps, and they share one Gradio concurrency id. Every click carries the id of the item the page showed; if it is not the
current one (another tab, a restart), nothing is written and the page reloads with a notice. A
collapsible box has a short reference of the Verdict Standard
(`docs/reviews/verdict-standard/doc.md`).

## Files

- **Items (input):** jsonl of `banhammer.labeling.PilotItem`, for example
  `review/messages/pilot/pilot_export.jsonl`. It holds message text, so it stays in the git-ignored
  `review/messages/pilot/` and is read in place, never copied. A pair id or a rule id repeated within
  an item, and a line that is not valid UTF-8, are refused with a line number. `invocation` (optional) is the bot prefix and command word the filter cut off the message (D39, amended 2026-12-04); the page shows it on its own line, `Bot command removed: <invocation>`, under the message, and hides the line when it is null.
- **Labels (output):** append-only jsonl of `core.records.HumanVerdictLabel`: `pair_id`, `verdict`,
  `severity`, `rule_ids`, `discretion_used`, `skipped`, `labelled_at`, `annotator`. No message text, so
  it may be tracked by git under `review/messages/`. Each record is one `write` on a file opened in
  append mode (never through a symbolic link) and fsynced before the page moves on; if the file does
  not end in a newline, the record starts with one. The last record of a pair in file order is in
  force (`HumanLabelReader.resolve`, no clock involved); the earlier ones stay as the history. A write
  that fails shows a message and does not move the walk.

## Modules

| Module | Public names | Purpose |
|---|---|---|
| `item_file.py` | `read_items` | Reads and checks the item file: valid lines, unique pair and rule ids, not empty. |
| `item_queue.py` | `ItemQueue` | The walk over the items: resume, the cursor over the history (back, keep), correction. |
| `label_form.py` | `LabelForm`, `LabelBuilder` | The form of the page and its validation into a `HumanVerdictLabel`. |
| `label_log.py` | `LabelLog` | The append-only label file. |
| `item_view.py` | `render_item`, `ItemView` | The plain text the page shows for an item, and the form of an existing record. |
| `session.py` | `AnnotationSession` | Queue, builder and log together, every action bound to the shown item; no web framework. |
| `arguments.py` | `AppArguments` | The command line. |
| `origin_guard.py` | `OriginGuard` | ASGI middleware: 403 for a request whose `Origin` is not its own (scheme `http`, host and port equal to `Host`). |
| `gradio_view.py` | `LabelPage` | The Gradio page: the only module that imports Gradio. |
| `label_app.py` | `main` | Entry point. |

## Privacy and safety notes

Gradio's API is on by default and has no login, so the page is hardened (D3, H14):

- The server binds `127.0.0.1` and never `share=True`.
- `TrustedHostMiddleware` accepts only the `Host` names `127.0.0.1` and `localhost` (any port), which
  stops DNS rebinding and works through an SSH tunnel. `OriginGuard` answers 403 to a request that
  carries an `Origin` that is not its own: the scheme must be `http` and the host and port must equal
  the `Host` header (so a page of another site, or another local server on another port, is refused).
- A login is required: user `annotator`, password from `secrets.token_urlsafe(32)` made per run and
  printed once to the console. Gradio's endpoints answer 401 without it.
- The event bindings are `api_visibility="private"`, so the page's endpoints are not listed in the API
  docs and are not callable by the Gradio client libraries. This is not "no API": Gradio still
  serves its HTTP routes (`/gradio_api/...`), and the login, the `Host` check and the origin check
  are what protect them. The footer links to the API docs are off.
- Analytics and the version check are off (`analytics_enabled=False`), so nothing is sent out; run
  history, the monitoring page and server-side rendering are off; the working directory is a blocked
  path, uploads are capped at 1 kb, and temporary files are deleted after an hour.
- Message, parent, rule and removed-command texts go into plain text boxes, never into Markdown, so a message cannot
  load a remote image or link into the page.
- Logs and error messages carry pair ids and counts only; a bad line in a file is named by its number.
- The label file has no text field at all (`HumanVerdictLabel` forbids extra keys; a test pins the
  field list) and its `annotator` is a pseudonym.

## Running the tests

```
uv run pytest tests/annotation tests/core/test_records.py
```

They use placeholder texts, a temporary directory and no network. Only `test_gradio_view.py` imports
Gradio: it builds the page and calls its handlers directly; it does not start a server.

## Known limitations

- The running page was checked by hand against Gradio 6.33 over HTTP (login, host and origin refusals,
  load, a refused save, a save), not in a browser, and there is no automated test of a live server.
- The rule dropdowns offer the numbers 1 to the largest ruleset of the item file, for every item
  (Gradio checks a submitted choice against the choices the page was built with). A number beyond the
  current item's rules is refused on save.
- One annotator at a time: the walk is in the server process and shared by every tab; the page
  state in a tab only holds the shown item id.
- `starlette` is imported directly (middleware) and is declared as a dependency of its own.
