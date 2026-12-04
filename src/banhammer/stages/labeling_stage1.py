"""DVC stage `labeling_stage1`: the Stage-1 verdict of every pair, by the local judge (D29).

Functional module: entry point of a DVC stage, run as the stage module of the same name.
"""

import os
from contextlib import closing

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import (
    API_KEY_VARIABLE,
    VERDICT_CALLS_FILE_NAME,
    VERDICT_EXAMPLES_FILE_NAME,
    Budget,
    CallCache,
    CrisisRuleSettings,
    FewShotExamples,
    JudgeClient,
    JudgeModelSettings,
    ShuffleSeeder,
    Stage1CallSettings,
    Stage1Labeler,
    Stage1Provenance,
    Stage1Settings,
    Stage1Stage,
    Stage1Store,
    VerdictPrompt,
    VllmJudgeBackend,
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
    Seeder(params.core.seed).seed_everything()
    settings = params.labeling
    corpus = RulesStore(params.rules.output_dir).read_corpus()
    examples = FewShotExamples(
        params.stage1.prompts_dir / VERDICT_EXAMPLES_FILE_NAME
    ).read_for_labelling(allow_placeholders=params.stage1.allow_placeholder_examples)
    prompt = VerdictPrompt(
        params.judge,
        corpus.rulesets,
        examples.examples,
        params.policy.crisis_rule_ids,
        params.stage1.parent_max_characters,
    )
    with (
        closing(CallCache(settings.cache_dir / VERDICT_CALLS_FILE_NAME)) as cache,
        closing(VllmJudgeBackend(settings, os.environ.get(API_KEY_VARIABLE))) as backend,
    ):
        spent = cache.cost_of(params.judge.model, params.judge.revision, prompt.prompt_version)
        judge = JudgeClient(backend, cache, Budget(params.stage1.max_calls, spent), settings)
        stage = Stage1Stage(
            Stage1Labeler(
                judge,
                prompt,
                ShuffleSeeder(params.core.seed),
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
        )
        pairs = PairingStore(params.pairing.output_dir).read_pairs()
        messages = MessageStore(params.messages.output_dir).read_messages()
        stage.run(pairs, messages.select(MESSAGE_COLUMNS).collect())


if __name__ == "__main__":
    main()
