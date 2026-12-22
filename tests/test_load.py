"""Пункт 1: чтение данных из файла."""
import pytest

from flight_delay import REQUIRED_COLUMNS, load_data


def test_load_returns_expected_columns(data_dir):
    df = load_data(data_dir / "sample.csv")
    assert list(df.columns) == REQUIRED_COLUMNS


def test_load_returns_expected_number_of_rows(data_dir):
    df = load_data(data_dir / "sample.csv")
    assert len(df) == 10


def test_load_returns_expected_values(data_dir):
    df = load_data(data_dir / "sample.csv")
    # первая строка исходного датасета
    first = df.iloc[0]
    assert first["id"] == 1
    assert first["Airline"] == "CO"
    assert first["Flight"] == 269
    assert first["AirportFrom"] == "SFO"
    assert first["AirportTo"] == "IAH"
    assert first["DayOfWeek"] == 3
    assert first["Time"] == 15
    assert first["Length"] == 205
    assert first["Delay"] == 1
    # и несколько сводных значений по всему фрагменту
    assert df["Length"].sum() == 2034
    assert df["Delay"].sum() == 7
    assert df["id"].tolist() == list(range(1, 11))


def test_load_missing_file_raises(tmp_path):
    missing = tmp_path / "no_such_file.csv"
    with pytest.raises(FileNotFoundError) as err:
        load_data(missing)
    assert "не найден" in str(err.value)
    assert "no_such_file.csv" in str(err.value)
