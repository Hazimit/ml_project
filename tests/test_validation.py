"""Пункт 2: проверка состава столбцов и значений на некорректных данных."""
import pandas as pd
import pytest

from flight_delay import DataValidationError, load_data, validate_data


def test_correct_data_passes(sample_df):
    assert validate_data(sample_df) is True


# пример некорректных данных 1: нет обязательного столбца (файл без Length)
def test_missing_column_file(data_dir):
    with pytest.raises(DataValidationError) as err:
        load_data(data_dir / "bad_missing_column.csv")
    assert err.value.column == "Length"
    assert "Length" in str(err.value)


def test_renamed_column(sample_df):
    df = sample_df.rename(columns={"AirportTo": "Airport_To"})
    with pytest.raises(DataValidationError) as err:
        validate_data(df)
    assert err.value.column == "AirportTo"


# пример некорректных данных 2: текст в числовом столбце (Time = "утро")
def test_text_in_numeric_column_file(data_dir):
    with pytest.raises(DataValidationError) as err:
        load_data(data_dir / "bad_text_in_number.csv")
    assert err.value.column == "Time"
    assert "утро" in str(err.value)


# пример некорректных данных 3: неизвестная метка целевого класса (Delay = 2)
def test_unknown_target_label_file(data_dir):
    with pytest.raises(DataValidationError) as err:
        load_data(data_dir / "bad_target_label.csv")
    assert err.value.column == "Delay"
    assert "2" in str(err.value)


@pytest.mark.parametrize("column, value", [
    ("DayOfWeek", 8),
    ("Time", 1500),
    ("Length", -10),
])
def test_out_of_range_values(sample_df, column, value):
    df = sample_df.copy()
    df.loc[0, column] = value
    with pytest.raises(DataValidationError) as err:
        validate_data(df)
    assert err.value.column == column


def test_empty_category(sample_df):
    df = sample_df.copy()
    df["Airline"] = df["Airline"].astype(object)
    df.loc[2, "Airline"] = None
    with pytest.raises(DataValidationError) as err:
        validate_data(df)
    assert err.value.column == "Airline"


def test_processing_stops_on_first_problem(data_dir):
    # load_data не возвращает таблицу, если данные плохие
    result = None
    with pytest.raises(DataValidationError):
        result = load_data(data_dir / "bad_target_label.csv")
    assert result is None
