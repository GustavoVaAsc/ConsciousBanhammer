"""DVC stage `messages_commands`: flag the bot commands of the message pool with the local judge.

Functional module: entry point of a DVC stage, run as the stage module of the same name.
"""

import os
from contextlib import closing
from pathlib import Path

from pydantic import ConfigDict

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, SettingsModel, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import (
    API_KEY_VARIABLE,
    COMMAND_CALLS_FILE_NAME,
    COMMAND_PROMPT_VERSION,
    COMMAND_SAMPLE_STREAM,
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
from banhammer.messages import MessageStore

MESSAGE_COLUMNS = ("message_id", "text")


class PoolLocation(SettingsModel):
    """The one `messages` key this stage reads: where `messages.parquet` is.

    The view ignores the other keys of the section, so the stage reruns only when this one changes.
    """

    model_config = ConfigDict(extra="ignore")

    output_dir: Path


class Params(StageParams):
    """The `params.yaml` sections `messages_commands` reads."""

    core: SeedSettings
    judge_7b: JudgeModelSettings
    labeling: LabelingSettings
    messages: PoolLocation


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory.

    The key of the judge is read from the environment (`VLLM_API_KEY`), never from a file the
    stage declares. A run served entirely by the call cache needs neither the key nor the judge.
    """
    params = start_stage(Params)
    seeder = Seeder(params.core.seed)
    seeder.seed_everything()
    settings = params.labeling
    with (
        closing(CallCache(settings.cache_dir / COMMAND_CALLS_FILE_NAME)) as cache,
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
            CommandStore(settings.output_dir),
            CommandProvenance(judge=params.judge_7b, labeling=settings),
            InvocationStripper(rule),
        )
        messages = MessageStore(params.messages.output_dir).read_messages()
        stage.run(messages.select(MESSAGE_COLUMNS).collect())


if __name__ == "__main__":
    main()
