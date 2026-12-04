"""DVC stage `labeling_stepb`: the hosted Step-B label of each pair with a hit, by two models (D43).

Functional module: entry point of a DVC stage, run as the stage module of the same name.
"""

import os
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass

import polars as pl

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import (
    HIT_HARD_NEGATIVES,
    OPENROUTER_API_KEY_VARIABLE,
    STEPB_CALLS_FILE_NAME,
    STEPB_LABELLING_SUBSET_STREAM,
    STEPB_LEAD_BACKOFF_STREAM,
    STEPB_SECOND_BACKOFF_STREAM,
    STEPB_SPOT_CHECK_STREAM,
    VERDICT_EXAMPLES_FILE_NAME,
    Budget,
    CommandStore,
    CrisisRuleSettings,
    FewShotExamples,
    FewShotFile,
    HostedCandidatesSettings,
    HostedModelSettings,
    JudgeClient,
    JudgeModelSettings,
    OpenRouterJudgeBackend,
    OpenRouterSettings,
    OrderedWorkers,
    PairScope,
    PoolMessages,
    PromptSettings,
    RetryPacer,
    ShuffleSeeder,
    SpotCheckQueue,
    Stage1Hits,
    Stage1Identity,
    Stage1ReadSettings,
    Stage1Store,
    StepBLabellingCallSettings,
    StepBLabellingProvenance,
    StepBLabellingSettings,
    StepBLabellingStage,
    StepBLabellingStore,
    StepBPanel,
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
from banhammer.rules import Ruleset, RulesLocationSettings, RulesStore


class Params(StageParams):
    """The `params.yaml` sections `labeling_stepb` reads."""

    core: SeedSettings
    judge: JudgeModelSettings
    labeling: StepBLabellingCallSettings
    stage1: Stage1ReadSettings
    stepb_labelling: StepBLabellingSettings
    stepb_bakeoff: HostedCandidatesSettings
    openrouter: OpenRouterSettings
    policy: CrisisRuleSettings
    enrichment: EnrichmentPoolSettings
    rules: RulesLocationSettings


@dataclass(frozen=True)
class _Prompts:
    two_step: TwoStepPrompt
    rulesets: Sequence[Ruleset]
    examples: FewShotFile


def _prompt_settings(params: Params, judge: JudgeModelSettings) -> PromptSettings:
    return PromptSettings(
        judge=judge,
        crisis_rule_ids=frozenset(params.policy.crisis_rule_ids),
        parent_max_characters=params.stage1.parent_max_characters,
        hit_variant=params.stage1.hit_variant,
    )


def _read_prompts(params: Params) -> _Prompts:
    corpus = RulesStore(params.rules.output_dir).read_corpus()
    examples = FewShotExamples(
        params.stage1.prompts_dir / VERDICT_EXAMPLES_FILE_NAME
    ).read_for_labelling(allow_placeholders=params.stage1.allow_placeholder_examples)
    two_step = TwoStepPrompt(
        _prompt_settings(params, params.judge),
        corpus.rulesets,
        examples.examples,
        HIT_HARD_NEGATIVES,
    )
    return _Prompts(two_step, corpus.rulesets, examples)


def _items(params: Params) -> pl.DataFrame:
    enriched = params.enrichment
    pairs = PairingStore(enriched.output_dir).read_pairs()
    messages = PoolMessages(
        MessageStore(enriched.output_dir),
        CommandStore(params.labeling.output_dir),
        CommandStore(enriched.commands_dir),
    )
    return with_message_text(unique_pairs(pairs), messages.read())


def _verdict_step(
    prompts: _Prompts, params: Params, pin: HostedModelSettings, client: JudgeClient
) -> VerdictStep:
    prompt = VerdictPrompt(
        _prompt_settings(params, pin),
        prompts.two_step.prompt_version,
        prompts.rulesets,
        prompts.examples.examples,
    )
    return VerdictStep(client, prompt)


def _provenance(
    params: Params, prompts: _Prompts, lead: HostedModelSettings, second: HostedModelSettings
) -> StepBLabellingProvenance:
    return StepBLabellingProvenance(
        lead=lead,
        second=second,
        step_a_model=params.judge.model,
        step_a_revision=params.judge.revision,
        prompt_version=prompts.two_step.prompt_version,
        prompt_hash=prompts.two_step.prompt_hash,
        examples_are_placeholders=prompts.examples.placeholder,
        pair_limit=params.stepb_labelling.pair_limit,
    )


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory.

    Step A is never run: the hits of each pair are those in the Stage-1 labels, which must have
    been made with the prompt, the local judge and the hit threshold of this run, as the Stage-1
    metrics record. Step B is asked of `stepb_labelling.lead_model`, whose answer is the label,
    and of `stepb_labelling.second_model`, a second opinion, both through OpenRouter and each
    pinned to its entry in `stepb_bakeoff.candidates`, with the key from the environment
    (`OPENROUTER_API_KEY`, never from a file the stage declares). Both go through the one call
    cache `stepb_bakeoff_calls.jsonl`, the dollar ledger of the bake-off, and one budget under
    the cap `openrouter.max_cost_usd` over every run and model. A run served entirely by the
    ledger needs no key.

    The stage sends private message text to OpenRouter and spends money on a cold ledger, so it
    stops at once unless `stepb_labelling.send_pairs_to_openrouter` is true. It stops when the
    ledger does not exist unless `openrouter.start_new_ledger` is true (a new ledger would start
    the cap from $0), and it stops when that switch is true and the ledger exists, so the switch
    works once. Run it alone (`dvc repro --single-item labeling_stepb`) and not as part of a
    full `dvc repro`.
    """
    params = start_stage(Params)
    seeder = Seeder(params.core.seed)
    seeder.seed_everything()
    settings = params.stepb_labelling
    settings.require_approval()
    lead_pin = params.stepb_bakeoff.named(settings.lead_model)
    second_pin = params.stepb_bakeoff.named(settings.second_model)
    prompts = _read_prompts(params)
    stage1 = Stage1Store(params.stage1.output_dir)
    hits = Stage1Hits(
        stage1.read_labels(),
        Stage1Identity(
            prompts.two_step.prompt_hash,
            params.judge.model,
            params.judge.revision,
            params.stage1.hit_threshold,
        ),
        Stage1Identity.of_metrics(stage1.read_metrics()),
    )
    items = _items(params)
    scoped = PairScope(
        settings.pair_limit, seeder.numpy_generator(STEPB_LABELLING_SUBSET_STREAM)
    ).select(items, hits)
    openrouter = params.openrouter
    api_key = os.environ.get(OPENROUTER_API_KEY_VARIABLE)
    with (
        closing(
            open_ledger(
                params.labeling.cache_dir / STEPB_CALLS_FILE_NAME,
                start_new_ledger=openrouter.start_new_ledger,
            )
        ) as ledger,
        closing(OpenRouterJudgeBackend(openrouter, api_key, lead_pin)) as lead_backend,
        closing(OpenRouterJudgeBackend(openrouter, api_key, second_pin)) as second_backend,
    ):
        budget = Budget(
            openrouter.max_cost_usd, ledger.total_cost(), openrouter.max_call_cost_usd, unit="USD"
        )
        lead_client = JudgeClient(
            lead_backend,
            ledger,
            budget,
            openrouter,
            RetryPacer.hosted(openrouter, seeder.numpy_generator(STEPB_LEAD_BACKOFF_STREAM)),
        )
        second_client = JudgeClient(
            second_backend,
            ledger,
            budget,
            openrouter,
            RetryPacer.hosted(openrouter, seeder.numpy_generator(STEPB_SECOND_BACKOFF_STREAM)),
        )
        StepBLabellingStage(
            StepBPanel(
                _verdict_step(prompts, params, lead_pin, lead_client),
                _verdict_step(prompts, params, second_pin, second_client),
                ShuffleSeeder(params.core.seed),
                budget,
                OrderedWorkers(settings.concurrency),
            ),
            SpotCheckQueue(
                settings.agreed_sample_size, seeder.numpy_generator(STEPB_SPOT_CHECK_STREAM)
            ),
            StepBLabellingStore(settings.output_dir),
            _provenance(params, prompts, lead_pin, second_pin),
            UnansweredLimits(
                params.labeling.max_consecutive_invalid, params.labeling.max_invalid_share
            ),
        ).run(scoped, items.height)


if __name__ == "__main__":
    main()
