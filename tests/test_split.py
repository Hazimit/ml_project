"""Пункт 4: разбиение на обучающую и тестовую выборки."""
import pandas as pd
import pytest

from flight_delay import clean_data, load_data, split_data


@pytest.fixture
def small_df():
    # 20 строк с уникальными индексами 100..119, классы пополам
    n = 20
    return pd.DataFrame({
        "Airline": ["CO"] * n,
        "AirportFrom": ["SFO"] * n,
        "AirportTo": ["IAH"] * n,
        "DayOfWeek": [3] * n,
        "Time": range(n),
        "Length": [200.0] * n,
        "length_was_zero": [0] * n,
        "Delay": [0, 1] * (n // 2),
    }, index=range(100, 100 + n))


def test_no_common_rows(small_df):
    X_train, X_test, _, _ = split_data(small_df)
    assert set(X_train.index).isdisjoint(X_test.index)


def test_no_rows_lost_and_sizes(small_df):
    X_train, X_test, _, _ = split_data(small_df)
    assert set(X_train.index) | set(X_test.index) == set(small_df.index)
    assert (len(X_train), len(X_test)) == (16, 4)


def test_targets_match_source_rows(small_df):
    X_train, X_test, y_train, y_test = split_data(small_df)
    for X, y in [(X_train, y_train), (X_test, y_test)]:
        assert X.index.equals(y.index)
        assert y.tolist() == small_df.loc[X.index, "Delay"].tolist()
        assert X["Time"].tolist() == small_df.loc[X.index, "Time"].tolist()


def test_class_balance_is_kept(small_df):
    _, _, y_train, y_test = split_data(small_df)
    assert y_train.mean() == 0.5
    assert y_test.mean() == 0.5


def test_split_is_reproducible(small_df):
    first = split_data(small_df)
    second = split_data(small_df)
    assert first[1].index.tolist() == second[1].index.tolist()


def test_target_is_not_in_features(data_dir):
    df = clean_data(load_data(data_dir / "pipeline_sample.csv"))
    X_train, X_test, _, _ = split_data(df)
    assert "Delay" not in X_train.columns
    assert "Delay" not in X_test.columns
