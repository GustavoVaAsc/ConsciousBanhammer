"""DVC stage `messages_ingest`: download the source dataset and write the raw messages.

Functional module: entry point of a DVC stage, run as `python -m banhammer.stages.messages_ingest`.
"""

from banhammer.core.settings import StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.messages import (
    DiscordDataAdapter,
    IngestSettings,
    IngestStage,
    MessageStore,
    download_source,
)


class Params(StageParams):
    """The `params.yaml` sections `messages_ingest` reads."""

    messages: IngestSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory.

    Downloads the dataset at the commit pinned in `params.yaml`, and refuses to run while the
    revision is the all-zero placeholder.
    """
    settings = start_stage(Params).messages
    files = download_source(settings.source, settings.raw_dir)
    adapter = DiscordDataAdapter(files, settings.source.columns, settings.source.repo_id)
    IngestStage(adapter, MessageStore(settings.output_dir)).run()


if __name__ == "__main__":
    main()
