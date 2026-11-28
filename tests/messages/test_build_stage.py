from pathlib import Path

import torch

from banhammer.embeddings import EmbedderSettings
from banhammer.messages import (
    BuildStage,
    IngestReport,
    MessagePoolBuilder,
    MessageStore,
    Provenance,
)
from dedup_corpus import E1, E2, E3, S1, S2, S3, VECTORS, CorpusDetector
from embedder_double import FakeEmbedder
from message_frames import raw_frame
from messages_params import messages_settings

TEXTS = [E1, E2, E3, S1, S2, S3]
CPU = torch.device("cpu")


def test_the_build_writes_the_boundary_the_manifest_and_the_calibration_candidates(
    tmp_path: Path,
) -> None:
    store = MessageStore(tmp_path)
    raw = raw_frame([{"message_id": f"m{index}", "text": text} for index, text in enumerate(TEXTS)])
    store.write_raw(raw)
    store.write_ingest_report(
        IngestReport(rows=raw.height, dropped_oversize=0, mentions_replaced={})
    )
    embedder_settings = EmbedderSettings(
        model="org/embedder", revision="ab" * 20, batch_size=2, max_seq_length=8
    )
    builder = MessagePoolBuilder.assemble(
        Provenance(42, messages_settings(), embedder_settings),
        FakeEmbedder(VECTORS),
        CorpusDetector(),
        CPU,
    )
    assert BuildStage(store, builder).run() == len(TEXTS)
    assert store.read_messages().collect().height == len(TEXTS)
    assert store.read_manifest().counts.raw == len(TEXTS)
    assert (tmp_path / "translation_calibration.jsonl").is_file()
