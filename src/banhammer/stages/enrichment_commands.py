"""DVC stage `enrichment_commands`: flag the bot commands among the mined messages (D44).

Functional module: entry point of a DVC stage, run as
`python -m banhammer.stages.enrichment_commands`.

The frozen pool passed the command filter (D39) in `messages_commands`, which never saw the
messages mined later, so the mined ones pass the same filter, the same prompt and the same judge
model, in a stage of their own that writes its flags, texts and call cache beside the mined
messages. External messages skip the filter: they are comments with a label, not bot invocations.
The judge must be up and serve the 7B (`judge_7b`), as for `messages_commands`; a warm call
cache needs no judge.
"""

import os
from contextlib import closing

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import (
    API_KEY_VARIABLE,
    COMMAND_PROMPT_VERSION,
    COMMAND_SAMPLE_STREAM,
    MINED_COMMAND_CALLS_FILE_NAME,
    Budget,
    CallCache,
    CandidateRule,
    CommandClassifier,
    CommandPrompt,
    CommandProvenance,
    CommandSampler,
    CommandStage,
    CommandStore,
    InvocationStripper,
    JudgeClient,
    JudgeModelSettings,
    LabelingSettings,
    VllmJudgeBackend,
)
from banhammer.messages import MiningLocationSettings, MiningStore
from banhammer.pairing import EnrichmentCommandsSettings

MESSAGE_COLUMNS = ("message_id", "text")


class Params(StageParams):
    """The `params.yaml` sections `enrichment_commands` reads."""

    core: SeedSettings
    judge_7b: JudgeModelSettings
    labeling: LabelingSettings
    mining: MiningLocationSettings
    enrichment: EnrichmentCommandsSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory.

    The key of the judge is read from the environment (`VLLM_API_KEY`), as in `messages_commands`.
    """
    params = start_stage(Params)
    seeder = Seeder(params.core.seed)
    seeder.seed_everything()
    settings = params.labeling
    with (
        closing(CallCache(settings.cache_dir / MINED_COMMAND_CALLS_FILE_NAME)) as cache,
        closing(
            VllmJudgeBackend(settings, os.environ.get(API_KEY_VARIABLE), params.judge_7b)
        ) as backend,
    ):
        spent = cache.cost_of(
            params.judge_7b.model, params.judge_7b.revision, COMMAND_PROMPT_VERSION
        )
        judge = JudgeClient(backend, cache, Budget(settings.max_calls, spent), settings)
        rule = CandidateRule(settings)
        classifier = CommandClassifier(
            judge,
            CommandPrompt(params.judge_7b.model, params.judge_7b.revision),
            rule,
            settings.max_consecutive_invalid,
            settings.max_invalid_share,
        )
        stage = CommandStage(
            classifier,
            CommandSampler(settings.sample_size, seeder.numpy_generator(COMMAND_SAMPLE_STREAM)),
            CommandStore(params.enrichment.commands_dir),
            CommandProvenance(judge=params.judge_7b, labeling=settings),
            InvocationStripper(rule),
        )
        mined = MiningStore(params.mining.output_dir).read_mined()
        stage.run(mined.select(MESSAGE_COLUMNS))


if __name__ == "__main__":
    main()
