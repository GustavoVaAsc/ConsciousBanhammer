"""Escaping of untrusted text that reaches a chat-template prompt (D43).

Functional module: one stateless text transformation shared by the judge prompts and the guard.

A message, a parent or a list of ids reaches a prompt as JSON, so quotes and line breaks inside it
are escaped and the text cannot end its own quotation or add a line of the template. The
characters `<`, `>` and `|` are written as JSON unicode escapes, so no chat-template special token
such as `<|im_end|>` or `<|eot_id|>` survives in an untrusted value, and the text still reads back
unchanged with `json.loads`.
"""

import json

from banhammer.core.constants import TEMPLATE_SPECIAL_CHARACTERS

TEMPLATE_SPECIAL_ESCAPES = {
    ord(character): f"\\u{ord(character):04x}" for character in TEMPLATE_SPECIAL_CHARACTERS
}


def escaped_json(value: object) -> str:
    """`value` as JSON with no `<`, `>` or `|`, so untrusted text cannot write a special token."""
    encoded = json.dumps(value, ensure_ascii=False)
    return encoded.translate(TEMPLATE_SPECIAL_ESCAPES)
