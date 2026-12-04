"""By-hand stage `labeling_stepb_bakeoff`: a hosted Step-B judge scored on the owner's dev labels.

Functional module: entry point of a stage run by hand, as the stage module of the same name.
"""

import os
from contextlib import closing

from banhammer.core.records import HumanLabelReader
from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import (
    DEV_HUMAN_LABELS_FILE_NAME,
    HIT_BAKEOFF_CALLS_FILE_NAME,
    HIT_HARD_NEGATIVES,
    OPENROUTER_API_KEY_VARIABLE,
    STEPB_BAKEOFF_BACKOFF_STREAM,
    STEPB_CALLS_FILE_NAME,
    STEPB_SUBSET_STREAM,
    VERDICT_EXAMPLES_FILE_NAME,
    Budget,
    CacheOnlyBackend,
    CallCache,
    CommandStore,
    CrisisRuleSettings,
    DevDrawLocationSettings,
    FewShotExamples,
    HitDetector,
    JudgeClient,
    JudgeModelSettings,
    OpenRouterJudgeBackend,
    OpenRouterSettings,
    PilotDirectorySettings,
    PilotStore,
    PoolMessages,
    PromptSettings,
    RetryPacer,
    ShuffleSeeder,
    Stage1CallSettings,
    Stage1PromptSettings,
    StepBBakeoffSettings,
    StepBJudge,
    StepBProvenance,
    StepBStage,
    StepBStore,
    TwoStepPrompt,
    UnansweredLimits,
    VerdictPrompt,
    VerdictStep,
    open_ledger,
    unique_pairs,
    with_message_text,
)
from banhammer.messages import MessageStore
from banhammer.pairing import EnrichmentPoolSettings, PairingStore
from banhammer.rules import RulesLocationSettings, RulesStore

STEP_A_FILLED_BY = (
    "run `labeling_hit_bakeoff` with the same judge, hit variant and prompt "
    "(`uv run --env-file .env dvc repro --single-item labeling_hit_bakeoff`)"
)


class Params(StageParams):
    """The `params.yaml` sections `labeling_stepb_bakeoff` reads."""

    core: SeedSettings
    judge: JudgeModelSettings
    labeling: Stage1CallSettings
    stage1: Stage1PromptSettings
    stepb_bakeoff: StepBBakeoffSettings
    openrouter: OpenRouterSettings
    dev_export: DevDrawLocationSettings
    pilot: PilotDirectorySettings
    policy: CrisisRuleSettings
    enrichment: EnrichmentPoolSettings
    rules: RulesLocationSettings


def _prompt_settings(params: Params, judge: JudgeModelSettings) -> PromptSettings:
    return PromptSettings(
        judge=judge,
        crisis_rule_ids=frozenset(params.policy.crisis_rule_ids),
        parent_max_characters=params.stage1.parent_max_characters,
        hit_variant=params.stepb_bakeoff.hit_variant,
    )


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory.

    Step A is read from the call cache of `labeling_hit_bakeoff` for the local judge of `judge`
    and the hit variant and threshold of `stepb_bakeoff`; a call that is not there stops the run,
    and no local judge is ever called. Step B is asked of `stepb_bakeoff.candidate` through
    OpenRouter, pinned to the provider of its entry in `stepb_bakeoff.candidates`, with the key
    from the environment (`OPENROUTER_API_KEY`, never from a file the stage declares), under the
    dollar cap `openrouter.max_cost_usd` over every run and model of this workspace's ledger (a
    ledger that does not exist stops the run unless `openrouter.start_new_ledger` is true). It is
    run by hand and is not a DVC stage, because a rerun by `dvc repro` would spend money; one
    candidate per run, one report per candidate, so the candidates are compared by changing
    `stepb_bakeoff.candidate`.
    A run served entirely by the hosted call cache needs no key.
    """
    params = start_stage(Params)
    seeder = Seeder(params.core.seed)
    seeder.seed_everything()
    settings = params.labeling
    hosted = params.stepb_bakeoff.selected
    corpus = RulesStore(params.rules.output_dir).read_corpus()
    examples = FewShotExamples(
        params.stage1.prompts_dir / VERDICT_EXAMPLES_FILE_NAME
    ).read_for_labelling(allow_placeholders=params.stage1.allow_placeholder_examples)
    prompt = TwoStepPrompt(
        _prompt_settings(params, params.judge),
        corpus.rulesets,
        examples.examples,
        HIT_HARD_NEGATIVES,
    )
    verdict_prompt = VerdictPrompt(
        _prompt_settings(params, hosted),
        prompt.prompt_version,
        corpus.rulesets,
        examples.examples,
    )
    draw_dir = params.dev_export.draw_dir
    labels = HumanLabelReader().read_resolved(draw_dir / DEV_HUMAN_LABELS_FILE_NAME)
    draw = PilotStore(params.pilot.review_dir, params.stepb_bakeoff.output_dir).read_dev_draw()
    enriched = params.enrichment
    pairs = PairingStore(enriched.output_dir).read_pairs()
    messages = PoolMessages(
        MessageStore(enriched.output_dir),
        CommandStore(settings.output_dir),
        CommandStore(enriched.commands_dir),
    )
    items = with_message_text(unique_pairs(pairs), messages.read())
    openrouter = params.openrouter
    with (
        closing(CallCache(settings.cache_dir / HIT_BAKEOFF_CALLS_FILE_NAME)) as step_a_cache,
        closing(
            open_ledger(
                settings.cache_dir / STEPB_CALLS_FILE_NAME,
                start_new_ledger=openrouter.start_new_ledger,
            )
        ) as step_b_cache,
        closing(
            OpenRouterJudgeBackend(openrouter, os.environ.get(OPENROUTER_API_KEY_VARIABLE), hosted)
        ) as backend,
    ):
        step_a_client = JudgeClient(
            CacheOnlyBackend(HIT_BAKEOFF_CALLS_FILE_NAME, STEP_A_FILLED_BY),
            step_a_cache,
            Budget(1),
            settings,
        )
        budget = Budget(
            openrouter.max_cost_usd,
            step_b_cache.total_cost(),
            openrouter.max_call_cost_usd,
            unit="USD",
        )
        step_b_client = JudgeClient(
            backend,
            step_b_cache,
            budget,
            openrouter,
            RetryPacer.hosted(openrouter, seeder.numpy_generator(STEPB_BAKEOFF_BACKOFF_STREAM)),
        )
        StepBStage(
            StepBJudge(
                HitDetector(step_a_client, prompt.hit, params.stage1.concurrency),
                VerdictStep(step_b_client, verdict_prompt),
                ShuffleSeeder(params.core.seed),
                params.stepb_bakeoff.hit_threshold,
            ),
            StepBStore(params.stepb_bakeoff.output_dir),
            StepBProvenance(
                model=hosted.model,
                provider=hosted.provider,
                provider_name=hosted.provider_name,
                quantization=hosted.quantization,
                pinned_on=hosted.pinned_on,
                revision=hosted.revision,
                step_a_model=params.judge.model,
                step_a_revision=params.judge.revision,
                hit_variant=params.stepb_bakeoff.hit_variant,
                hit_threshold=params.stepb_bakeoff.hit_threshold,
                prompt_version=prompt.prompt_version,
                prompt_hash=prompt.prompt_hash,
                examples_are_placeholders=examples.placeholder,
                pair_limit=params.stepb_bakeoff.pair_limit,
            ),
            UnansweredLimits(settings.max_consecutive_invalid, settings.max_invalid_share),
            seeder.numpy_generator(STEPB_SUBSET_STREAM),
        ).run(items, draw or (), labels)


if __name__ == "__main__":
    main()
