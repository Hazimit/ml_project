"""Пункт 3: предобработка - медиана, масштабирование, кодирование категорий."""
import numpy as np
import pandas as pd
import pytest

from flight_delay import FreqEncoder, RouteLengthImputer, clean_data, make_preprocessor


def make_rows(lengths, route=("SFO", "IAH"), airline="CO"):
    n = len(lengths)
    return pd.DataFrame({
        "Airline": [airline] * n,
        "AirportFrom": [route[0]] * n,
        "AirportTo": [route[1]] * n,
        "DayOfWeek": [3] * n,
        "Time": [100 * (i + 1) for i in range(n)],
        "Length": np.array(lengths, dtype=float),
        "length_was_zero": [0] * n,
    })


def test_gap_is_filled_with_train_median():
    # обучающие значения 2, 4, 6 -> медиана 4
    imputer = RouteLengthImputer().fit(make_rows([2, 4, 6]))
    result = imputer.transform(make_rows([np.nan]))
    assert result["Length"].tolist() == [4]


def test_median_does_not_depend_on_test_values():
    # в проверочных данных есть 1000, но медиана всё равно берётся из train
    imputer = RouteLengthImputer().fit(make_rows([2, 4, 6]))
    result = imputer.transform(make_rows([np.nan, 1000]))
    assert result["Length"].tolist() == [4, 1000]


def test_route_median_and_common_median():
    train = pd.concat([make_rows([2, 4, 6]), make_rows([10, 20, 30], route=("LAX", "JFK"))])
    imputer = RouteLengthImputer().fit(train)
    # у каждого маршрута своя медиана
    assert imputer.transform(make_rows([np.nan], route=("LAX", "JFK")))["Length"].tolist() == [20]
    # маршрута не было в train -> общая медиана чисел 2, 4, 6, 10, 20, 30 = 8
    assert imputer.transform(make_rows([np.nan], route=("ANC", "SEA")))["Length"].tolist() == [8]


def test_suspect_flag():
    imputer = RouteLengthImputer().fit(make_rows([100, 100, 100]))
    result = imputer.transform(make_rows([100, 40, 210, 200]))
    assert result["length_suspect"].tolist() == [0, 1, 1, 0]


def test_clean_marks_zero_length_and_removes_duplicates(sample_df):
    df = sample_df.copy()
    df.loc[0, "Length"] = 0
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)  # полный дубликат
    result = clean_data(df)
    assert len(result) == 10
    assert result["length_was_zero"].tolist() == [1] + [0] * 9
    assert np.isnan(result.loc[0, "Length"])


def test_frequency_encoding():
    train = pd.DataFrame({"AirportFrom": ["SFO", "SFO", "SFO", "LAX"]})
    encoder = FreqEncoder().fit(train)
    new = pd.DataFrame({"AirportFrom": ["SFO", "LAX", "ANC"]})
    # SFO 3 из 4, LAX 1 из 4, ANC в train не было
    assert encoder.transform(new).ravel().tolist() == [0.75, 0.25, 0]


def test_time_scaling():
    # Time в train: 100, 200, 300 -> среднее 200, ст. отклонение sqrt(20000 / 3)
    prep = make_preprocessor().fit(make_rows([2, 4, 6]))
    names = list(prep.named_steps["columns"].get_feature_names_out())
    values = prep.transform(make_rows([2, 4, 6]))[:, names.index("time__Time")]
    expected = 100 / np.sqrt(20000 / 3)
    assert values == pytest.approx([-expected, 0, expected])


def test_one_hot_encoding_of_airline():
    train = pd.concat([make_rows([2, 4], airline="CO"), make_rows([6], airline="AA")])
    prep = make_preprocessor().fit(train)
    names = list(prep.named_steps["columns"].get_feature_names_out())
    cols = [names.index("onehot__Airline_AA"), names.index("onehot__Airline_CO")]
    assert prep.transform(make_rows([4], airline="CO"))[0, cols].tolist() == [0, 1]
    # неизвестная авиакомпания не ломает обработку, а даёт нули
    assert prep.transform(make_rows([4], airline="ZZ"))[0, cols].tolist() == [0, 0]
