from pathlib import Path

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.pairing import PAIRS_FILE_NAME
from banhammer.rules import CANONICAL_CLUSTERS_FILE_NAME
from banhammer.stages import split_invariants
from invariant_artifacts import expected_artifacts, missing_artifacts


def test_a_partial_set_of_artifacts_is_reported_as_missing(
    tmp_path: Path,
) -> None:
    params = split_invariants.Params.load(Path(PARAMS_FILE_NAME))
    relocated = params.model_copy(
        update={
            section: getattr(params, section).model_copy(update={"output_dir": tmp_path / section})
            for section in ("labeling", "messages", "pairing", "rules")
        }
    )
    assert missing_artifacts(relocated) == expected_artifacts(relocated)
    (tmp_path / "pairing").mkdir()
    (tmp_path / "pairing" / PAIRS_FILE_NAME).touch()
    still_missing = missing_artifacts(relocated)
    assert tmp_path / "pairing" / PAIRS_FILE_NAME not in still_missing
    assert tmp_path / "rules" / CANONICAL_CLUSTERS_FILE_NAME in still_missing
    assert len(still_missing) == len(expected_artifacts(relocated)) - 1
