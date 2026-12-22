"""Пункт 7: весь пайплайн одним тестом, от файла до итоговой метрики."""
import pytest

from flight_delay import CLASSES, DataValidationError, run_pipeline


def test_full_pipeline(data_dir):
    # 300 строк из Airlines.csv, test = 20% = 60 строк. main.py вызывает эту же функцию
    result = run_pipeline(data_dir / "pipeline_sample.csv")
    assert len(result["X_test"]) == 60
    assert len(result["y_pred"]) == len(result["X_test"]) == len(result["y_test"])
    assert set(result["y_pred"]) <= set(CLASSES)
    assert set(result["metrics"]) == {"accuracy", "f1", "roc_auc"}
    assert 0 <= result["metrics"]["roc_auc"] <= 1


def test_pipeline_is_reproducible(data_dir):
    first = run_pipeline(data_dir / "pipeline_sample.csv")
    second = run_pipeline(data_dir / "pipeline_sample.csv")
    assert first["metrics"] == second["metrics"]


def test_pipeline_stops_on_bad_file(data_dir):
    with pytest.raises(DataValidationError) as err:
        run_pipeline(data_dir / "bad_target_label.csv")
    assert err.value.column == "Delay"
