"""DVC stage `labeling_stage1`: the Stage-1 verdict of every pair, by the local judge (D29, D43).

Functional module: entry point of a DVC stage, run as the stage module of the same name.
"""

import os
from contextlib import closing

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import (
    API_KEY_VARIABLE,
    HIT_HARD_NEGATIVES,
    STAGE1_SUBSET_STREAM,
    VERDICT_CALLS_FILE_NAME,
    VERDICT_EXAMPLES_FILE_NAME,
    Budget,
    CallCache,
    CommandStore,
    CrisisRuleSettings,
    FewShotExamples,
    JudgeClient,
    JudgeModelSettings,
    PromptSettings,
    ShuffleSeeder,
    Stage1CallSettings,
    Stage1Labeler,
    Stage1Provenance,
    Stage1Settings,
    Stage1Stage,
    Stage1Store,
    TwoStepJudge,
    TwoStepPrompt,
    VllmJudgeBackend,
    with_stripped_commands,
)
from banhammer.messages import MessagesLocationSettings, MessageStore
from banhammer.pairing import PairingLocationSettings, PairingStore
from banhammer.rules import RulesLocationSettings, RulesStore

MESSAGE_COLUMNS = ("message_id", "text")


class Params(StageParams):
    """The `params.yaml` sections `labeling_stage1` reads."""

    core: SeedSettings
    judge: JudgeModelSettings
    labeling: Stage1CallSettings
    stage1: Stage1Settings
    policy: CrisisRuleSettings
    messages: MessagesLocationSettings
    pairing: PairingLocationSettings
    rules: RulesLocationSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory.

    The key of the judge is read from the environment (`VLLM_API_KEY`), never from a file the
    stage declares. A run served entirely by the call cache needs neither the key nor the judge.
    """
    params = start_stage(Params)
    seeder = Seeder(params.core.seed)
    seeder.seed_everything()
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
            hit_variant=params.stage1.hit_variant,
        ),
        corpus.rulesets,
        examples.examples,
        HIT_HARD_NEGATIVES,
    )
    with (
        closing(CallCache(settings.cache_dir / VERDICT_CALLS_FILE_NAME)) as cache,
        closing(
            VllmJudgeBackend(settings, os.environ.get(API_KEY_VARIABLE), params.judge)
        ) as backend,
    ):
        spent = cache.cost_of(params.judge.model, params.judge.revision, prompt.prompt_version)
        judge = JudgeClient(backend, cache, Budget(params.stage1.max_calls, spent), settings)
        stage = Stage1Stage(
            Stage1Labeler(
                TwoStepJudge(
                    judge,
                    prompt,
                    ShuffleSeeder(params.core.seed),
                    params.stage1.hit_threshold,
                    params.stage1.concurrency,
                ),
                settings.max_consecutive_invalid,
                settings.max_invalid_share,
            ),
            Stage1Store(params.stage1.output_dir),
            Stage1Provenance(
                judge=params.judge,
                stage1=params.stage1,
                examples_are_placeholders=examples.placeholder,
                prompt_version=prompt.prompt_version,
                prompt_hash=prompt.prompt_hash,
            ),
            corpus.rulesets,
            seeder.numpy_generator(STAGE1_SUBSET_STREAM),
        )
        pairs = PairingStore(params.pairing.output_dir).read_pairs()
        messages = MessageStore(params.messages.output_dir).read_messages()
        texts = CommandStore(settings.output_dir).read_texts()
        stage.run(pairs, with_stripped_commands(messages.select(MESSAGE_COLUMNS).collect(), texts))


if __name__ == "__main__":
    main()
