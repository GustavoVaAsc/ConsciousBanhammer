from pathlib import Path

RULESET_TEMPLATE = """\
ruleset_id: {ruleset_id}
platform: reddit
language: {language}
source_url: https://example.org/{ruleset_id}
harvest_date: {date}
terms_note: Public rule page.
rules:
  - rule_id: {ruleset_id}-1
    ruleset_id: {ruleset_id}
    text: {text}
    rule_type: conduct
    discretion_flag: false
"""
RULESETS = {
    "one": ("en", "2026-11-01", "No insults."),
    "two": ("es", "2026-11-02", "No insultos."),
    "three": ("en", "2026-11-03", "No insults toward streamers."),
    "four": ("en", "2026-11-04", "Stay on topic."),
}
VECTORS = {
    "No insults.": [1.0, 0.0, 0.0],
    "No insultos.": [0.98, 0.2, 0.0],
    "No insults toward streamers.": [0.9, 0.0, 0.44],
    "Stay on topic.": [0.0, 0.0, 1.0],
}
PROBABILITIES = {
    ("No insults.", "No insultos."): 0.95,
    ("No insultos.", "No insults."): 0.9,
    ("No insults.", "No insults toward streamers."): 0.1,
    ("No insults toward streamers.", "No insults."): 0.9,
}


def write_rulesets(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for ruleset_id, (language, date, text) in RULESETS.items():
        content = RULESET_TEMPLATE.format(
            ruleset_id=ruleset_id, language=language, date=date, text=text
        )
        (directory / f"{ruleset_id}.yaml").write_text(content, encoding="utf-8")
    return directory
