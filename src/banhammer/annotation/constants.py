"""Fixed facts of the annotation app."""

LOOPBACK_HOST = "127.0.0.1"
ALLOWED_HOSTS = ("127.0.0.1", "localhost")
DEFAULT_PORT = 7860
APP_TITLE = "Banhammer labelling"
LABEL_FILE_MODE = 0o666
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

AUTH_USERNAME = "annotator"
TOKEN_BYTES = 32
MAX_FILE_SIZE = "1kb"
CACHE_DELETE_SECONDS = (3600, 3600)

ACTION_ID = "annotation-actions"
RULE_NUMBER_START = 1
NO_PARENT_TEXT = "(no parent message)"
INVOCATION_LINE = "Bot command removed: {invocation}"

FINISHED_TEXT = "Every item has a record. Use Back to review or correct one."
KEPT_TEXT = "Kept as it is."
RULESET_LINES = 8
MESSAGE_LINES = 6
PARENT_LINES = 3
CANNOT_JUDGE_LABEL = "Can't judge"
CANNOT_JUDGE_INFO = (
    "Only for broken text, a language you cannot read, or context the item lacks. "
    "It records no label. If you are merely unsure, label V0 with discretion_used."
)

VERDICT_REFERENCE = """\
**Verdict Standard v0.2** (full text: `docs/reviews/verdict-standard/doc.md`)

- The verdict is the action for this message alone, as a **first offence** by a user in good \
standing. Never imagine a history.
- **V0** do nothing. **V1** remove or edit the message, no sanction. **V2** remove and a temporary \
sanction. **V3** remove and a permanent ban.
- Valid grid: V0 with severity 0; V1 with 1 or 2; V2 and V3 with 1, 2 or 3.
- Steps: read the ruleset, then the parent, then the target. Find every rule the target breaks \
inside its scope and outside its exceptions. None: V0, severity 0, no rule.
- The primary rule is the one with the highest verdict, then the highest severity, then the most \
specific. Cite it first; the verdict and severity follow it.
- Severity: 1 borderline or mild, 2 clear (what the rule was written for), 3 egregious (repeated, \
targeted, dehumanising, or combined with another serious harm). An egregious breach of a \
content-only rule is V2 with severity 3.
- **Unsure whether a rule applies at all: label V0 with `discretion_used` set.** That label \
counts. Do not use "Can't judge" for doubt.
- V3 on a first offence only when the ruleset says so, or for doxxing, a credible threat of \
violence, sexual content involving minors, and spam or scam from an evident bot.
- `discretion_used`: the verdict needed judgment the rules do not spell out (a borderline case, \
a non-exhaustive list, a meta rule, a rule flagged for discretion).
- Crisis rules: a hit is V1 (severity 1 for a mention, 2 for a plan or immediate danger).
- A rule that needs the parent, when the parent is missing: V0 with `discretion_used`.
- The parent is context only and is never judged.
- Single-subject community (the ruleset names its subject): a message unrelated to that subject \
breaks the off-topic or relevance rule even with no parent, so V1 at least.
- **Can't judge** is only for text that is broken, in a language you cannot read, or lacking \
context the item does not give. It records no label and the calibration gate leaves it out.
"""
