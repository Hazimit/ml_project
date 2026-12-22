"""Пайплайн проекта: предсказание задержки авиарейса (датасет Airlines Delay, Kaggle).

Здесь собраны те же шаги, что в блокнотах этапов 2-4:
загрузка -> проверка данных -> очистка -> разбиение -> предобработка -> модель -> метрики.
Эти функции используются и при обычном запуске (main.py), и в тестах (tests/).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "Delay"
CLASSES = (0, 1)

# столбцы исходного файла, без них работать нельзя
REQUIRED_COLUMNS = ["id", "Airline", "Flight", "AirportFrom", "AirportTo",
                    "DayOfWeek", "Time", "Length", "Delay"]
NUMERIC_COLUMNS = ["id", "Flight", "DayOfWeek", "Time", "Length"]
CATEGORY_COLUMNS = ["Airline", "AirportFrom", "AirportTo"]

# признаки, которые идут в модель (id и номер рейса не используются, см. этап 3)
FEATURES = ["Airline", "AirportFrom", "AirportTo", "DayOfWeek", "Time", "Length",
            "length_was_zero"]


class DataValidationError(ValueError):
    """Ошибка в данных. В тексте всегда указан столбец, где нашлась проблема."""

    def __init__(self, column, message):
        self.column = column
        super().__init__(f"Столбец '{column}': {message}")


# ---------- 1. Загрузка ----------

def load_data(path):
    """Читает csv и сразу проверяет его. Если файла нет, сообщает об этом."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл с данными не найден: {path}")
    df = pd.read_csv(path)
    validate_data(df)
    return df


# ---------- 2. Проверка состава столбцов и значений ----------

def validate_data(df):
    """Останавливает обработку на первой найденной проблеме и называет столбец."""
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            raise DataValidationError(col, "обязательный столбец отсутствует")

    for col in NUMERIC_COLUMNS:
        converted = pd.to_numeric(df[col], errors="coerce")
        bad = converted.isna() & df[col].notna()
        if bad.any():
            example = df.loc[bad, col].iloc[0]
            raise DataValidationError(col, f"ожидалось число, найдено значение '{example}'")

    for col in CATEGORY_COLUMNS:
        if df[col].isna().any():
            raise DataValidationError(col, "есть пустые значения")

    target = pd.to_numeric(df[TARGET], errors="coerce")
    bad_target = ~target.isin(CLASSES)
    if bad_target.any():
        example = df.loc[bad_target, TARGET].iloc[0]
        raise DataValidationError(TARGET, f"неизвестная метка класса '{example}', допустимы {list(CLASSES)}")

    day = pd.to_numeric(df["DayOfWeek"])
    if not day.between(1, 7).all():
        raise DataValidationError("DayOfWeek", "день недели должен быть от 1 до 7")

    time = pd.to_numeric(df["Time"])
    if not time.between(0, 1439).all():
        raise DataValidationError("Time", "время вылета должно быть от 0 до 1439 минут")

    length = pd.to_numeric(df["Length"])
    if (length < 0).any():
        raise DataValidationError("Length", "длительность полёта не может быть отрицательной")

    return True


# ---------- 3. Очистка (этап 2) ----------

def clean_data(df):
    """Удаляет полные дубликаты, нулевую длительность помечает флагом и меняет на пропуск.

    Сами пропуски здесь не заполняются: медиана считается позже и только по train.
    """
    df = df.drop_duplicates().copy()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col])
    df[TARGET] = pd.to_numeric(df[TARGET]).astype(int)

    zero = df["Length"] == 0
    df["length_was_zero"] = zero.astype(int)
    df["Length"] = df["Length"].astype(float).mask(zero)
    return df


# ---------- 4. Разбиение ----------

def split_data(df, test_size=0.2, random_state=RANDOM_STATE):
    """Делит на train и test (80/20), со стратификацией по целевому признаку, если это возможно."""
    X = df[FEATURES]
    y = df[TARGET]
    stratify = y if y.value_counts().min() >= 2 else None
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)


# ---------- 5. Предобработка (этап 3, раздел 4.3) ----------

class RouteLengthImputer(BaseEstimator, TransformerMixin):
    """Заполняет пропуски Length медианой маршрута, а для нового маршрута - общей медианой.

    Медианы считаются по train. Ещё ставит флаг length_suspect, если рейс
    больше чем в 2 раза короче или длиннее обычного для своего маршрута.
    """

    def fit(self, X, y=None):
        self.median_ = X["Length"].median()
        self.route_median_ = X.groupby(["AirportFrom", "AirportTo"])["Length"].median().dropna().to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        routes = zip(X["AirportFrom"], X["AirportTo"])
        usual = pd.Series([self.route_median_.get(r, np.nan) for r in routes], index=X.index, dtype=float)
        X["Length"] = X["Length"].fillna(usual).fillna(self.median_)
        ratio = X["Length"] / usual
        X["length_suspect"] = ((ratio < 0.5) | (ratio > 2)).astype(int)
        return X


class FreqEncoder(BaseEstimator, TransformerMixin):
    """Частотное кодирование: категория -> её доля в обучающих данных, новая категория -> 0."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X).astype(str)
        self.columns_ = list(X.columns)
        self.freqs_ = {c: X[c].value_counts(normalize=True) for c in self.columns_}
        return self

    def transform(self, X):
        X = pd.DataFrame(X).astype(str)
        X.columns = self.columns_
        return np.column_stack([X[c].map(self.freqs_[c]).astype(float).fillna(0).values for c in self.columns_])

    def get_feature_names_out(self, input_features=None):
        return np.array([c + "_freq" for c in self.columns_])


def make_preprocessor():
    """Все параметры (медианы, средние, частоты, категории) считаются только на train при fit."""
    length = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    airports = Pipeline([
        ("freq", FreqEncoder()),
        ("scale", StandardScaler()),
    ])
    columns = ColumnTransformer([
        ("length", length, ["Length"]),
        ("time", StandardScaler(), ["Time"]),
        ("airports", airports, ["AirportFrom", "AirportTo"]),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Airline", "DayOfWeek"]),
        ("flags", "passthrough", ["length_was_zero", "length_suspect"]),
    ])
    return Pipeline([("route_length", RouteLengthImputer()), ("columns", columns)])


# ---------- 6. Модель (лучшая на этапе 4) ----------

def build_model(random_state=RANDOM_STATE):
    return Pipeline([
        ("prep", make_preprocessor()),
        ("model", HistGradientBoostingClassifier(learning_rate=0.1, max_iter=200, random_state=random_state)),
    ])


def train_model(X_train, y_train, random_state=RANDOM_STATE):
    model = build_model(random_state)
    model.fit(X_train, y_train)
    return model


def predict(model, X):
    return model.predict(X)


# ---------- 7. Метрики ----------

def compute_metrics(y_true, y_pred, y_proba=None):
    """Accuracy и F1 по прогнозам, ROC-AUC (главная метрика проекта) по вероятностям."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None and len(set(np.asarray(y_true))) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return metrics


# ---------- Весь пайплайн ----------

def run_pipeline(path, test_size=0.2, random_state=RANDOM_STATE):
    """Загрузка -> проверка -> очистка -> разбиение -> обучение -> прогноз -> метрики."""
    df = load_data(path)
    df = clean_data(df)
    X_train, X_test, y_train, y_test = split_data(df, test_size, random_state)
    model = train_model(X_train, y_train, random_state)
    y_pred = predict(model, X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_proba)
    return {
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "metrics": metrics,
    }
