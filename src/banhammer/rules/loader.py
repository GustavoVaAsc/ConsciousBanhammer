"""Reads the curated ruleset files: one YAML file per ruleset, validated on load (D28)."""

from collections.abc import Hashable
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from banhammer.core.constants import CLIP_LIMIT
from banhammer.core.text import clip
from banhammer.rules.constants import MAX_RULESET_FILE_BYTES, MERGE_TAG, RULESET_FILE_SUFFIX
from banhammer.rules.corpus import RuleCorpus
from banhammer.rules.errors import RuleCorpusError, RulesetFormatError
from banhammer.rules.records import Ruleset, describe_validation_error

NODE_REFUSED = "anchors, aliases, merge keys refused"


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader for hand-written rulesets.

    It rejects a mapping key written twice instead of keeping the last, and it rejects anchors,
    aliases and merge keys: a few lines of aliases expand into a structure of exponential size,
    and a curated file has no use for them.
    """

    def compose_node(self, parent: yaml.Node | None, index: int) -> yaml.Node | None:
        # https://github.com/python/typeshed/tree/main/stubs/PyYAML: stubs leave peek_event untyped
        event = self.peek_event()  # type: ignore[no-untyped-call]
        if isinstance(event, yaml.events.NodeEvent) and event.anchor is not None:
            raise yaml.composer.ComposerError(
                None,
                None,
                NODE_REFUSED,
                # https://github.com/python/typeshed/tree/main/stubs/PyYAML: two Mark classes
                event.start_mark,  # type: ignore[arg-type]
            )
        return super().compose_node(parent, index)

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        seen: set[Hashable] = set()
        for key_node, _ in node.value:
            if key_node.tag == MERGE_TAG:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    NODE_REFUSED,
                    key_node.start_mark,
                )
            key = self.construct_object(key_node, deep=True)
            if isinstance(key, Hashable) and key in seen:
                message = f"duplicate key {clip(key)}"
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark, message, key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


class RuleCorpusLoader:
    """Loads the ruleset files a curator wrote and checks them as one corpus.

    Every failure names the file, so a curator can fix the record that caused it.
    """

    def load_ruleset(self, path: Path) -> Ruleset:
        """Parse and validate one ruleset file; its stem must equal its `ruleset_id`.

        Raises:
            RulesetFormatError: The file cannot be read or parsed, is not a mapping, does not
                match the record format, or is named differently from its ruleset id.
        """
        document = self._read_document(path)
        try:
            ruleset = Ruleset.model_validate(document)
        except ValidationError as error:
            message = f"{path}: {describe_validation_error(error)}"
            raise RulesetFormatError(message) from error
        if path.stem != ruleset.ruleset_id:
            message = (
                f"{path}: file name must be {ruleset.ruleset_id[:CLIP_LIMIT]}{RULESET_FILE_SUFFIX}"
            )
            raise RulesetFormatError(message)
        return ruleset

    def load_directory(self, directory: Path) -> RuleCorpus:
        """Load every `.yaml` file of `directory` into one corpus; other files are ignored.

        Raises:
            RulesetFormatError: The directory is missing or holds no ruleset file, or a file
                fails as in `load_ruleset`.
            RuleCorpusError: Two files share a ruleset id or a rule id.
        """
        if not directory.is_dir():
            message = f"{directory}: ruleset directory is missing"
            raise RulesetFormatError(message)
        paths = sorted(directory.glob(f"*{RULESET_FILE_SUFFIX}"))
        if not paths:
            message = f"{directory}: no {RULESET_FILE_SUFFIX} ruleset files"
            raise RulesetFormatError(message)
        rulesets = tuple(self.load_ruleset(path) for path in paths)
        try:
            return RuleCorpus(rulesets=rulesets)
        except ValidationError as error:
            message = f"{directory}: {describe_validation_error(error)}"
            raise RuleCorpusError(message) from error

    def _read_document(self, path: Path) -> object:
        try:
            text = self._read_text(path)
            # https://pyyaml.org/wiki/PyYAMLDocumentation: _UniqueKeyLoader subclasses SafeLoader
            document = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506
        except yaml.YAMLError as error:
            message = f"{path}: cannot read ruleset: {_describe_yaml_error(error)}"
            raise RulesetFormatError(message) from error
        except (OSError, UnicodeDecodeError) as error:
            message = f"{path}: cannot read ruleset: {error}"
            raise RulesetFormatError(message) from error
        except RecursionError as error:
            message = f"{path}: cannot read ruleset: the document is nested too deeply"
            raise RulesetFormatError(message) from error
        if not isinstance(document, dict):
            message = f"{path}: top level must be a mapping"
            raise RulesetFormatError(message)
        return document

    def _read_text(self, path: Path) -> str:
        with path.open("rb") as stream:
            content = stream.read(MAX_RULESET_FILE_BYTES + 1)
        if len(content) > MAX_RULESET_FILE_BYTES:
            message = (
                f"{path}: cannot read ruleset: file is larger than {MAX_RULESET_FILE_BYTES} bytes"
            )
            raise RulesetFormatError(message)
        return content.decode("utf-8")


def _describe_yaml_error(error: yaml.YAMLError) -> str:
    """The problem and its position, without the lines of the file that PyYAML would quote."""
    if not isinstance(error, yaml.MarkedYAMLError):
        return type(error).__name__
    mark = error.problem_mark
    if mark is None:
        return clip(error.problem)
    return f"{clip(error.problem)} (line {mark.line + 1}, column {mark.column + 1})"
