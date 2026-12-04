"""DVC stage `enrichment_external`: fetch the external labelled sets and draw their messages (D44).

Functional module: entry point of a DVC stage, run as
`python -m banhammer.stages.enrichment_external`.

The stage downloads the files of the four sets named in `params.yaml` over HTTPS into `raw_dir`,
checks each against its pinned sha256 and draws a stratified sample of each set. A run refuses
while a checksum is still the all-zero placeholder. It needs no judge and no GPU.
"""

from contextlib import closing

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.messages import (
    ExternalDownloader,
    ExternalSettings,
    ExternalStage,
    ExternalStore,
    ScreeningSettings,
    TextScreen,
)


class Params(StageParams):
    """The `params.yaml` sections `enrichment_external` reads."""

    core: SeedSettings
    external: ExternalSettings
    screening: ScreeningSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    settings = params.external
    seeder = Seeder(params.core.seed)
    seeder.seed_everything()
    with (
        closing(ExternalDownloader(settings.raw_dir, settings.download)) as downloader,
        closing(TextScreen(params.screening.workers)) as screen,
    ):
        store = ExternalStore(settings.output_dir)
        ExternalStage(settings, downloader, store, seeder, screen).run()


if __name__ == "__main__":
    main()
