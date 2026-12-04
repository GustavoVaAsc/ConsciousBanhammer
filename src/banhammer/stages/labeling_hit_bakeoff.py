"""DVC stage `labeling_hit_bakeoff`: Step A of the judge scored on the owner's dev labels (D43).

Functional module: entry point of a DVC stage, run as the stage module of the same name.
"""

import os
from contextlib import closing

from banhammer.core.records import HumanLabelReader
from banhammer.core.settings import StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import (
    API_KEY_VARIABLE,
    DEV_HUMAN_LABELS_FILE_NAME,
    HIT_BAKEOFF_CALLS_FILE_NAME,
    HIT_HARD_NEGATIVES,
    VERDICT_EXAMPLES_FILE_NAME,
    BakeoffScorer,
    Budget,
    CallCache,
    CommandStore,
    CrisisRuleSettings,
    DevDrawLocationSettings,
    FewShotExamples,
    HitBakeoffProvenance,
    HitBakeoffSettings,
    HitBakeoffStage,
    HitBakeoffStore,
    HitDetector,
    JudgeClient,
    JudgeModelSettings,
    PilotDirectorySettings,
    PilotStore,
    PromptSettings,
    Stage1CallSettings,
    Stage1PromptSettings,
    TwoStepPrompt,
    UnansweredLimits,
    VllmJudgeBackend,
    unique_pairs,
    with_message_text,
    with_stripped_commands,
)
from banhammer.messages import MessagesLocationSettings, MessageStore
from banhammer.pairing import PairingLocationSettings, PairingStore
from banhammer.rules import RulesLocationSettings, RulesStore

MESSAGE_COLUMNS = ("message_id", "text")


class Params(StageParams):
    """The `params.yaml` sections `labeling_hit_bakeoff` reads."""

    judge: JudgeModelSettings
    labeling: Stage1CallSettings
    stage1: Stage1PromptSettings
    hit_bakeoff: HitBakeoffSettings
    dev_export: DevDrawLocationSettings
    pilot: PilotDirectorySettings
    policy: CrisisRuleSettings
    messages: MessagesLocationSettings
    pairing: PairingLocationSettings
    rules: RulesLocationSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory.

    The variant and the model are those of `hit_bakeoff.hit_variant` and `judge`, so a bake-off of
    several is one run after another with those keys changed; each run has its own report. The
    key of the judge is read from the environment (`VLLM_API_KEY`), never from a file the stage
    declares. A run served entirely by the call cache needs neither the key nor the judge.

    With `hit_bakeoff.hit_variant: evidence` the call cache of this stage holds quotes of message
    text and is private. Stage 1 has its own `stage1.hit_variant`, which this stage never reads;
    under `evidence`, Stage 1 writes such quotes into `verdict_calls.jsonl`, which must then be
    treated as private message text.
    """
    params = start_stage(Params)
    settings = params.labeling
    corpus = RulesStore(params.rules.output_dir).read_corpus()
    examples = FewShotExamples(
        params.stage1.prompts_dir / VERDICT_EXAMPLES_FILE_NAME
    ).read_for_labelling(allow_placeholders=params.stage1.allow_placeholder_examples)
    prompt = TwoStepPrompt(
        PromptSettings(
            judge=params.judge,
            crisis_rule_ids=frozenset(params.policy.crisis_rule_ids),
            parent_max_characters=params.stage1.parent_max_characters,
            hit_variant=params.hit_bakeoff.hit_variant,
        ),
        corpus.rulesets,
        examples.examples,
        HIT_HARD_NEGATIVES,
    )
    draw_dir = params.dev_export.draw_dir
    labels = HumanLabelReader().read_resolved(draw_dir / DEV_HUMAN_LABELS_FILE_NAME)
    draw = PilotStore(params.pilot.review_dir, params.hit_bakeoff.output_dir).read_dev_draw()
    pairs = PairingStore(params.pairing.output_dir).read_pairs()
    messages = MessageStore(params.messages.output_dir).read_messages()
    texts = CommandStore(settings.output_dir).read_texts()
    stripped = with_stripped_commands(messages.select(MESSAGE_COLUMNS).collect(), texts)
    items = with_message_text(unique_pairs(pairs), stripped)
    with (
        closing(CallCache(settings.cache_dir / HIT_BAKEOFF_CALLS_FILE_NAME)) as cache,
        closing(
            VllmJudgeBackend(settings, os.environ.get(API_KEY_VARIABLE), params.judge)
        ) as backend,
    ):
        spent = cache.cost_of(params.judge.model, params.judge.revision, prompt.prompt_version)
        judge = JudgeClient(backend, cache, Budget(params.hit_bakeoff.max_calls, spent), settings)
        HitBakeoffStage(
            HitDetector(judge, prompt.hit, params.stage1.concurrency),
            BakeoffScorer(params.hit_bakeoff.thresholds),
            HitBakeoffStore(params.hit_bakeoff.output_dir),
            HitBakeoffProvenance(
                model=params.judge.model,
                revision=params.judge.revision,
                hit_variant=params.hit_bakeoff.hit_variant,
                prompt_version=prompt.prompt_version,
                prompt_hash=prompt.prompt_hash,
                examples_are_placeholders=examples.placeholder,
            ),
            UnansweredLimits(settings.max_consecutive_invalid, settings.max_invalid_share),
        ).run(items, draw or (), labels)


if __name__ == "__main__":
    main()
