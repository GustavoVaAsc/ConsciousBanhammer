"""DVC stage `rules_presort`: sort the entailment review queue by the judge's P(same).

Functional module: entry point of a DVC stage, run as the stage module of the same name.
"""

import os
from contextlib import closing

from banhammer.core.settings import StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import (
    API_KEY_VARIABLE,
    RULE_PAIR_CALLS_FILE_NAME,
    RULE_PAIR_PROMPT_VERSION,
    Budget,
    CallCache,
    JudgeCallSettings,
    JudgeClient,
    JudgeModelSettings,
    PresortProvenance,
    PresortSettings,
    PresortSource,
    PresortStage,
    PresortStore,
    PresortValidator,
    RulePairPrompt,
    RulePairScorer,
    VllmJudgeBackend,
)
from banhammer.rules import ReviewFiles, RulesReviewSettings, RulesStore


class Params(StageParams):
    """The `params.yaml` sections `rules_presort` reads."""

    judge_7b: JudgeModelSettings
    labeling: JudgeCallSettings
    presort: PresortSettings
    rules: RulesReviewSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory.

    The key of the judge is read from the environment (`VLLM_API_KEY`), never from a file the
    stage declares. A run served entirely by the call cache needs neither the key nor the judge.
    """
    params = start_stage(Params)
    settings = params.labeling
    with (
        closing(CallCache(settings.cache_dir / RULE_PAIR_CALLS_FILE_NAME)) as cache,
        closing(
            VllmJudgeBackend(settings, os.environ.get(API_KEY_VARIABLE), params.judge_7b)
        ) as backend,
    ):
        spent = cache.cost_of(
            params.judge_7b.model, params.judge_7b.revision, RULE_PAIR_PROMPT_VERSION
        )
        judge = JudgeClient(backend, cache, Budget(params.presort.max_calls, spent), settings)
        stage = PresortStage(
            RulePairScorer(judge, RulePairPrompt(params.judge_7b.model, params.judge_7b.revision)),
            PresortSource(
                RulesStore(params.rules.output_dir), ReviewFiles(params.rules.review_dir)
            ),
            PresortStore(params.rules.review_dir, params.rules.output_dir),
            PresortValidator(params.presort.combination, params.presort.thresholds),
            PresortProvenance(judge=params.judge_7b, labeling=settings, presort=params.presort),
        )
        stage.run()


if __name__ == "__main__":
    main()
