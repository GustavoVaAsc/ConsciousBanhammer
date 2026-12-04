"""The Stage-1 prompt `verdict-v3`: the two steps of the judge under one version."""

import hashlib
import json
from collections.abc import Sequence

from banhammer.labeling.constants import (
    HIT_EVIDENCE_MAX_COMPLETION_TOKENS,
    HIT_EVIDENCE_RUBRIC,
    HIT_EVIDENCE_USER_TEMPLATE,
    HIT_EXAMPLES_HEADER,
    HIT_RUBRIC,
    HIT_SYSTEM_TEMPLATE,
    HIT_USER_TEMPLATE,
    JUDGE_TEMPERATURE,
    MAX_CITED_RULES,
    MAX_COMPLETION_TOKENS,
    PROMPT_HASH_LENGTH,
    SINGLE_SUBJECT_LABEL,
    VERDICT_EXAMPLES_HEADER,
    VERDICT_MAX_COMPLETION_TOKENS,
    VERDICT_PROMPT_VERSION,
    VERDICT_RUBRIC,
    VERDICT_RULESET_HEADER,
    VERDICT_SCHEMA_VERSION,
    VERDICT_SYSTEM_TEMPLATE,
    VERDICT_TOP_LOGPROBS,
    VERDICT_USER_TEMPLATE,
    VERDICT_VERSION_SEPARATOR,
)
from banhammer.labeling.hit_answer import hit_evidence_response_schema, hit_response_schema
from banhammer.labeling.hit_examples import HitExample, derive_hit_examples
from banhammer.labeling.hit_prompt import HitPrompt
from banhammer.labeling.prompt_settings import PromptSettings
from banhammer.labeling.verdict_examples import FewShotExample
from banhammer.labeling.verdict_prompt import VerdictPrompt
from banhammer.labeling.verdict_rendering import CRISIS_NOTE, DISCRETION_NOTE
from banhammer.rules import Ruleset


class TwoStepPrompt:
    """The two prompts of `verdict-v3`, the hit detector and the verdict, under one version.

    Step A (`hit`) asks, once per rule of the ruleset, whether the target breaks that rule, and
    step B (`verdict`) gives the verdict on the rules step A flagged. The version of every
    request of both steps is `verdict-v3+<hash>`, where the hash covers everything
    verdict-specific that is not per ruleset: both rubrics and the evidence rubric of step A,
    both steps' templates and headers, the hit variant of the settings, the worked examples of
    each step (the binary examples derived from the approved ones are part of it), the
    discretion and crisis notes, the crisis rule ids, the number of citations the schema admits,
    the version of the schema builder, the temperature, the token limits, the number of
    alternatives asked for, the schemas of step A, the label of the single subject and the
    parent cut. A change to any of them gets its own budget and its own cache keys, so labels
    made from different texts never share a version.
    The ruleset text is not in the hash: it changes the cache key of its own pairs. One version
    for both steps means one budget for all the calls of a run, `stage1.max_calls`.
    """

    def __init__(
        self,
        settings: PromptSettings,
        rulesets: Sequence[Ruleset],
        examples: Sequence[FewShotExample],
        hard_negatives: Sequence[tuple[str, str]],
    ) -> None:
        """Take the shared settings, the rulesets, the approved examples and the hard negatives.

        The binary examples of step A are derived from `examples` and `hard_negatives`
        (`derive_hit_examples`).

        Raises:
            VerdictExamplesError: The examples and the hard negatives do not give a valid set of
                binary examples.
        """
        hit_examples = derive_hit_examples(examples, hard_negatives)
        self._prompt_hash = _content_hash(settings, examples, hit_examples)
        version = f"{VERDICT_PROMPT_VERSION}{VERDICT_VERSION_SEPARATOR}{self._prompt_hash}"
        self._prompt_version = version
        self.hit = HitPrompt(settings, version, rulesets, hit_examples)
        self.verdict = VerdictPrompt(settings, version, rulesets, examples)

    @property
    def prompt_hash(self) -> str:
        """The first hex characters of the sha256 of the verdict-specific content."""
        return self._prompt_hash

    @property
    def prompt_version(self) -> str:
        """The version of every request of both steps: the prompt name and the hash."""
        return self._prompt_version


def _content_hash(
    settings: PromptSettings,
    examples: Sequence[FewShotExample],
    hit_examples: Sequence[HitExample],
) -> str:
    parts = (
        str(VERDICT_SCHEMA_VERSION),
        str(settings.parent_max_characters),
        str(MAX_CITED_RULES),
        repr(JUDGE_TEMPERATURE),
        str(MAX_COMPLETION_TOKENS),
        str(HIT_EVIDENCE_MAX_COMPLETION_TOKENS),
        str(VERDICT_MAX_COMPLETION_TOKENS),
        settings.hit_variant.value,
        SINGLE_SUBJECT_LABEL,
        str(VERDICT_TOP_LOGPROBS),
        HIT_RUBRIC,
        HIT_SYSTEM_TEMPLATE,
        HIT_USER_TEMPLATE,
        HIT_EXAMPLES_HEADER,
        HIT_EVIDENCE_RUBRIC,
        HIT_EVIDENCE_USER_TEMPLATE,
        json.dumps(hit_response_schema(), sort_keys=True),
        json.dumps(hit_evidence_response_schema(), sort_keys=True),
        VERDICT_RUBRIC,
        VERDICT_SYSTEM_TEMPLATE,
        VERDICT_USER_TEMPLATE,
        VERDICT_EXAMPLES_HEADER,
        VERDICT_RULESET_HEADER,
        DISCRETION_NOTE,
        CRISIS_NOTE,
        ",".join(sorted(settings.crisis_rule_ids)),
        *(example.model_dump_json() for example in hit_examples),
        *(example.model_dump_json() for example in examples),
    )
    digest = hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()
    return digest[:PROMPT_HASH_LENGTH]
