"""Пункт 6: метрики на примерах, которые считаются вручную."""
import pytest

from flight_delay import compute_metrics


def test_accuracy():
    # совпали 3 ответа из 4
    assert compute_metrics([0, 1, 1, 0], [0, 1, 0, 0])["accuracy"] == 0.75


def test_f1():
    # TP = 1, FP = 0, FN = 1: precision = 1, recall = 0.5, F1 = 2 * 1 * 0.5 / 1.5 = 2/3
    assert compute_metrics([0, 1, 1, 0], [0, 1, 0, 0])["f1"] == pytest.approx(2 / 3)


def test_roc_auc():
    # пары (класс 1, класс 0): 0.35 > 0.1, 0.35 < 0.4, 0.8 > 0.1, 0.8 > 0.4 -> верно 3 из 4
    metrics = compute_metrics([0, 0, 1, 1], [0, 0, 0, 1], [0.1, 0.4, 0.35, 0.8])
    assert metrics["roc_auc"] == 0.75


def test_f1_is_zero_when_no_delays_predicted():
    # так ведёт себя baseline этапа 4: всегда отвечает "вовремя"
    assert compute_metrics([0, 1, 1, 0], [0, 0, 0, 0])["f1"] == 0
