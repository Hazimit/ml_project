"""Пункт 5: обучение модели и прогнозирование."""
import numpy as np
import pytest

from flight_delay import CLASSES, FEATURES, clean_data, load_data, predict, split_data, train_model


@pytest.fixture(scope="module")
def trained():
    from conftest import DATA_DIR
    df = clean_data(load_data(DATA_DIR / "pipeline_sample.csv"))
    X_train, X_test, y_train, _ = split_data(df)
    return train_model(X_train, y_train), X_train, X_test, y_train


def test_predicted_labels_are_allowed_classes(trained):
    model, _, X_test, _ = trained
    objects = X_test.head(5)
    labels = predict(model, objects)
    assert len(labels) == 5
    assert set(labels) <= set(CLASSES)


def test_probabilities_are_correct(trained):
    model, _, X_test, _ = trained
    proba = model.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba.sum(axis=1), 1)


def test_model_handles_unknown_airline_and_airport(trained):
    model, _, X_test, _ = trained
    new = X_test.head(1).assign(Airline="ZZ", AirportFrom="XXX", AirportTo="YYY", Length=np.nan)
    assert predict(model, new[FEATURES])[0] in CLASSES


def test_training_is_reproducible(trained):
    model, X_train, X_test, y_train = trained
    again = train_model(X_train, y_train)
    assert np.array_equal(model.predict_proba(X_test), again.predict_proba(X_test))
