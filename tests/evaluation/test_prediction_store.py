from pathlib import Path

import polars as pl
import pytest

from banhammer.evaluation import SAMPLING_FILE_NAME, PredictionFileError, PredictionStore

FRAME = pl.DataFrame({"pair_id": ["a", "b"], "value": [1, 2]})
SAMPLING = pl.DataFrame({"pair_id": ["a"], "source": ["x"], "inclusion_probability": [0.5]})


S5_MODEL = "FacebookAI--xlm-roberta-base/rule_conditioned"


def write_fold(root: Path, model: str, fold: int) -> None:
    directory = root / model / f"fold_{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    FRAME.with_columns(pl.lit(fold).alias("marker")).write_parquet(
        directory / "predictions.parquet"
    )


def test_the_layout_is_the_one_the_training_stage_writes(tmp_path: Path) -> None:
    file = tmp_path / "FacebookAI--xlm-roberta-base" / "rule_conditioned" / "fold_3"
    file.mkdir(parents=True)
    FRAME.with_columns(pl.lit(3).alias("marker")).write_parquet(file / "predictions.parquet")
    predictions = PredictionStore(tmp_path, None).read_predictions([S5_MODEL], [3])
    assert predictions[S5_MODEL][3]["marker"].to_list() == [3, 3]


def test_the_file_of_a_fold_is_named_by_directory_and_file_name(tmp_path: Path) -> None:
    path = PredictionStore.fold_file(tmp_path, S5_MODEL, 2)
    assert path == tmp_path.joinpath(
        "FacebookAI--xlm-roberta-base", "rule_conditioned", "fold_2", "predictions.parquet"
    )


def test_the_predictions_of_each_model_and_fold_are_read_from_their_files(tmp_path: Path) -> None:
    models = ["a", S5_MODEL]
    for model in models:
        for fold in (1, 2):
            write_fold(tmp_path, model, fold)
    predictions = PredictionStore(tmp_path, None).read_predictions(models, [1, 2])
    assert {model: sorted(folds) for model, folds in predictions.items()} == {
        "a": [1, 2],
        S5_MODEL: [1, 2],
    }
    assert predictions[S5_MODEL][2]["marker"].to_list() == [2, 2]


def test_a_missing_fold_file_is_reported_with_its_path(tmp_path: Path) -> None:
    write_fold(tmp_path, "a", 1)
    with pytest.raises(PredictionFileError, match=r"a/fold_2/predictions\.parquet"):
        PredictionStore(tmp_path, None).read_predictions(["a"], [1, 2])


def test_a_file_that_is_not_parquet_is_reported(tmp_path: Path) -> None:
    (tmp_path / "a" / "fold_1").mkdir(parents=True)
    (tmp_path / "a" / "fold_1" / "predictions.parquet").write_text("not parquet", encoding="utf-8")
    with pytest.raises(PredictionFileError, match="cannot read"):
        PredictionStore(tmp_path, None).read_predictions(["a"], [1])


def test_without_a_sampling_directory_there_is_no_sampling_table(tmp_path: Path) -> None:
    assert PredictionStore(tmp_path, None).read_sampling() is None


def test_the_sampling_table_is_read_from_its_directory(tmp_path: Path) -> None:
    SAMPLING.write_parquet(tmp_path / SAMPLING_FILE_NAME)
    table = PredictionStore(tmp_path, tmp_path).read_sampling()
    assert table is not None
    assert table.equals(SAMPLING)


def test_a_missing_sampling_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(PredictionFileError, match=SAMPLING_FILE_NAME):
        PredictionStore(tmp_path, tmp_path).read_sampling()
