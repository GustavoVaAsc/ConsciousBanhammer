"""DVC stage `rules_candidates`: score the candidate rule pairs and queue the unsettled ones.

Functional module: entry point of a DVC stage, run as `python -m banhammer.stages.rules_candidates`.
"""

import torch

from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import seed_and_select_device, start_stage
from banhammer.embeddings import (
    EmbedderSettings,
    ExactNeighbourSearch,
    SentenceTransformerEmbedder,
)
from banhammer.rules import (
    CandidateGenerator,
    CandidateSettings,
    CandidateStage,
    CrossEncoderEntailmentScorer,
    ReviewFiles,
    RulesStore,
)


class Params(StageParams):
    """The `params.yaml` sections `rules_candidates` reads."""

    core: SeedSettings
    embedder: EmbedderSettings
    rules: CandidateSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    device = seed_and_select_device(params.core)
    search = ExactNeighbourSearch(
        k=params.rules.neighbours_k,
        chunk_size=params.rules.neighbours_chunk_size,
        device=device,
        min_score=params.rules.neighbours_min_cosine,
    )
    generator = CandidateGenerator(
        SentenceTransformerEmbedder.from_hub(params.embedder, device),
        search,
        CrossEncoderEntailmentScorer.from_hub(params.rules.nli, device, torch.float32),
        params.rules,
    )
    CandidateStage(
        RulesStore(params.rules.output_dir), generator, ReviewFiles(params.rules.review_dir)
    ).run()


if __name__ == "__main__":
    main()
