"""DVC stage `labeling_synthetic_check`: the synthetic examples a hosted two-model panel confirms.

Functional module: entry point of a DVC stage, run as the stage module of the same name.
"""

import os
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import (
    HIT_HARD_NEGATIVES,
    OPENROUTER_API_KEY_VARIABLE,
    STEPB_CALLS_FILE_NAME,
    STEPB_LEAD_BACKOFF_STREAM,
    STEPB_SECOND_BACKOFF_STREAM,
    VERDICT_EXAMPLES_FILE_NAME,
    Budget,
    CrisisRuleSettings,
    FewShotExamples,
    FewShotFile,
    HostedCandidatesSettings,
    HostedLedgerSettings,
    HostedModelSettings,
    JudgeClient,
    OpenRouterJudgeBackend,
    OpenRouterSettings,
    OrderedWorkers,
    PromptSettings,
    RetryPacer,
    ShuffleSeeder,
    StepBPanel,
    SyntheticCheckProvenance,
    SyntheticCheckSettings,
    SyntheticCheckStage,
    SyntheticScope,
    SyntheticScreen,
    SyntheticStore,
    TwoStepPrompt,
    UnansweredLimits,
    VerdictPrompt,
    VerdictPromptSettings,
    VerdictStep,
    open_ledger,
)
from banhammer.messages import MinorSexualGuard
from banhammer.rules import Ruleset, RulesLocationSettings, RulesStore


class Params(StageParams):
    """The `params.yaml` sections `labeling_synthetic_check` reads."""

    core: SeedSettings
    labeling: HostedLedgerSettings
    stage1: VerdictPromptSettings
    synthetic_check: SyntheticCheckSettings
    stepb_bakeoff: HostedCandidatesSettings
    openrouter: OpenRouterSettings
    policy: CrisisRuleSettings
    rules: RulesLocationSettings


@dataclass(frozen=True)
class _Prompts:
    two_step: TwoStepPrompt
    rulesets: Sequence[Ruleset]
    examples: FewShotFile


def _prompt_settings(params: Params, pin: HostedModelSettings) -> PromptSettings:
    return PromptSettings(
        judge=pin,
        crisis_rule_ids=frozenset(params.policy.crisis_rule_ids),
        parent_max_characters=params.stage1.parent_max_characters,
        hit_variant=params.stage1.hit_variant,
    )


def _read_prompts(params: Params, lead: HostedModelSettings) -> _Prompts:
    corpus = RulesStore(params.rules.output_dir).read_corpus()
    examples = FewShotExamples(
        params.stage1.prompts_dir / VERDICT_EXAMPLES_FILE_NAME
    ).read_for_labelling(allow_placeholders=params.stage1.allow_placeholder_examples)
    two_step = TwoStepPrompt(
        _prompt_settings(params, lead), corpus.rulesets, examples.examples, HIT_HARD_NEGATIVES
    )
    return _Prompts(two_step, corpus.rulesets, examples)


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


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory.

    Each synthetic example is asked of `synthetic_check.lead_model` and `second_model` through
    OpenRouter, each pinned to its entry in `stepb_bakeoff.candidates`, with the key from the
    environment (`OPENROUTER_API_KEY`, never from a file the stage declares), under the Step-B
    prompt `verdict-v3` with every rule of the example's ruleset presented as a hit, so the
    models choose the rule themselves. The example is kept only if both give its target verdict
    and cite its rule. Before any call an example the minors guard flags, or whose text holds a
    chat-template marker or a rule id of its own ruleset, is left out, never sent, and counted
    by id. A `synthetic_check.example_limit` of N checks only the first N examples of the file.
    Both models go through the call cache and the dollar ledger `stepb_bakeoff_calls.jsonl` of
    `labeling_stepb`, under the one cap `openrouter.max_cost_usd` over every run, stage and
    model, so a rerun costs nothing. The ledger is deliberately not declared in this stage's
    `dvc.yaml` entry, an exception to declaring every path: it is the persisted out of
    `labeling_stepb`, and two stages cannot write one path. A run served entirely by the ledger
    needs no key.

    The stage sends private synthetic text to OpenRouter and spends money on a cold ledger, so it
    stops at once unless `synthetic_check.send_pairs_to_openrouter` is true. It stops when the
    ledger does not exist unless `openrouter.start_new_ledger` is true (a new ledger would start
    the cap from $0), and it stops when that switch is true and the ledger exists, so the switch
    works once. Run it alone (`dvc repro --single-item labeling_synthetic_check`) and not as part
    of a full `dvc repro`.
    """
    params = start_stage(Params)
    seeder = Seeder(params.core.seed)
    seeder.seed_everything()
    settings = params.synthetic_check
    settings.require_approval()
    lead_pin = params.stepb_bakeoff.named(settings.lead_model)
    second_pin = params.stepb_bakeoff.named(settings.second_model)
    prompts = _read_prompts(params, lead_pin)
    examples = SyntheticStore(settings.input_dir).read_examples()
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
        SyntheticCheckStage(
            StepBPanel(
                _verdict_step(prompts, params, lead_pin, lead_client),
                _verdict_step(prompts, params, second_pin, second_client),
                ShuffleSeeder(params.core.seed),
                budget,
                OrderedWorkers(settings.concurrency),
            ),
            SyntheticScreen(MinorSexualGuard(), SyntheticScope(prompts.rulesets)),
            SyntheticStore(settings.output_dir),
            SyntheticCheckProvenance(
                lead=lead_pin,
                second=second_pin,
                prompt_version=prompts.two_step.prompt_version,
                prompt_hash=prompts.two_step.prompt_hash,
                examples_are_placeholders=prompts.examples.placeholder,
                example_limit=settings.example_limit,
            ),
            UnansweredLimits(
                params.labeling.max_consecutive_invalid, params.labeling.max_invalid_share
            ),
        ).run(examples)


if __name__ == "__main__":
    main()
