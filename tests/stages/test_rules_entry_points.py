import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.embeddings import SentenceTransformerEmbedder
from banhammer.rules import (
    CANDIDATE_PAIRS_FILE_NAME,
    CANONICAL_CLUSTERS_FILE_NAME,
    ENTAILMENT_DECISIONS_FILE_NAME,
    ENTAILMENT_QUEUE_FILE_NAME,
    RULES_FILE_NAME,
    RULESETS_FILE_NAME,
    SATURATION_CURVE_FILE_NAME,
    SPLIT_QUEUE_FILE_NAME,
    CrossEncoderEntailmentScorer,
    ReviewPendingError,
)
from banhammer.stages import rules_atomize, rules_candidates, rules_canonicalize
from embedder_double import FakeEmbedder
from entailment_double import FakeEntailmentScorer
from rule_stage_corpus import PROBABILITIES, VECTORS, write_rulesets

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    document["rules"] |= {
        "rulesets_dir": "in",
        "output_dir": "out",
        "review_dir": "review",
        "entail_high": 0.8,
        "entail_low": 0.2,
    }
    (tmp_path / PARAMS_FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")
    write_rulesets(tmp_path / "in")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def fake_embedder(settings: object, device: object) -> FakeEmbedder:
    return FakeEmbedder(VECTORS)


def fake_scorer(settings: object, device: object, dtype: object) -> FakeEntailmentScorer:
    return FakeEntailmentScorer(PROBABILITIES)


def test_the_three_stages_run_in_order_from_the_params_of_the_working_directory(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(SentenceTransformerEmbedder, "from_hub", fake_embedder)
    monkeypatch.setattr(CrossEncoderEntailmentScorer, "from_hub", fake_scorer)

    rules_atomize.main()
    assert pl.read_parquet(workspace / "out" / RULES_FILE_NAME).height == 4
    assert (workspace / "out" / RULESETS_FILE_NAME).is_file()

    rules_candidates.main()
    assert (workspace / "out" / CANDIDATE_PAIRS_FILE_NAME).is_file()
    queue = (workspace / "review" / ENTAILMENT_QUEUE_FILE_NAME).read_text(encoding="utf-8")
    assert [json.loads(line)["rule_b"] for line in queue.splitlines()] == ["three-1"]

    with pytest.raises(ReviewPendingError, match="1 review pair"):
        rules_canonicalize.main()
    assert not (workspace / "out" / CANONICAL_CLUSTERS_FILE_NAME).exists()

    decision = {"rule_a": "one-1", "rule_b": "three-1", "accept": False}
    (workspace / "review" / ENTAILMENT_DECISIONS_FILE_NAME).write_text(
        json.dumps(decision) + "\n", encoding="utf-8"
    )
    rules_canonicalize.main()
    assert (workspace / "out" / CANONICAL_CLUSTERS_FILE_NAME).is_file()
    assert (workspace / "out" / SATURATION_CURVE_FILE_NAME).is_file()
    assert (workspace / "review" / SPLIT_QUEUE_FILE_NAME).is_file()
