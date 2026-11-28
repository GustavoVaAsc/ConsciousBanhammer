"""DVC stage `messages_ingest`: download the selected source files and write the raw messages.

Functional module: entry point of a DVC stage, run as `python -m banhammer.stages.messages_ingest`.
"""

from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.messages import (
    DiscordUnveiledAdapter,
    IngestSettings,
    IngestStage,
    MessageStore,
    ServerSelector,
    SourceFetcher,
    disable_xet,
)


class Params(StageParams):
    """The `params.yaml` sections `messages_ingest` reads."""

    core: SeedSettings
    messages: IngestSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory.

    Draws the server files to read from the seed and the selection settings, downloads only
    those at the commit pinned in `params.yaml`, and refuses to run while the revision is the
    all-zero placeholder. Downloads use plain HTTP, not Xet, so the library keeps no chunk cache
    outside `raw_dir`.
    """
    params = start_stage(Params)
    disable_xet()
    settings = params.messages
    selector = ServerSelector.seeded(settings.source.selection, params.core.seed)
    fetched = SourceFetcher(settings.source, settings.raw_dir, selector).fetch()
    adapter = DiscordUnveiledAdapter(fetched.files, settings.source.repo_id)
    IngestStage(
        adapter, MessageStore(settings.output_dir), fetched.servers, settings.source.license
    ).run()


if __name__ == "__main__":
    main()
