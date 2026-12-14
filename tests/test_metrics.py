"""Metric definitions: macro-F1 over present classes, NaN for absent classes, Normal false-alarm rate."""
import math

import numpy as np

from espcl.metrics import classification_metrics, confusion, per_class_f1, per_class_recall


def test_perfect_prediction():
    y = np.array([0, 0, 1, 2, 3, 4])
    m = classification_metrics(y, y)
    assert m["accuracy"] == m["macro_f1"] == m["balanced_accuracy"] == 1.0
    assert m["normal_fpr"] == 0.0


def test_absent_class_is_nan_not_zero():
    y_true = np.array([0, 0, 1, 1])          # classes 2, 3, 4 absent from this held-out pump
    y_pred = np.array([0, 1, 1, 1])
    m = classification_metrics(y_true, y_pred)
    for k in ["recall_faulty_sensor", "recall_rubbing", "recall_misalignment"]:
        assert math.isnan(m[k])
    assert m["n_classes_present"] == 2
    # F1(Normal) = 2*1/(2+1) = 0.667, F1(Unbalance) = 2*2/(2+3) = 0.8 -> macro over the 2 present classes
    assert abs(m["macro_f1"] - (2 / 3 + 0.8) / 2) < 1e-12
    assert abs(m["normal_fpr"] - 0.5) < 1e-12


def test_false_predictions_of_absent_class_still_cost_precision():
    y_true = np.array([0, 0, 0, 0])
    y_pred = np.array([0, 0, 0, 4])          # a false Misalignment alarm
    f1 = per_class_f1(confusion(y_true, y_pred))
    assert math.isnan(f1[4]) and abs(f1[0] - 2 * 3 / (4 + 3)) < 1e-12


def test_balanced_accuracy_is_mean_recall():
    y_true = np.array([0] * 8 + [1] * 2)
    y_pred = np.array([0] * 8 + [0, 1])
    rec = per_class_recall(confusion(y_true, y_pred))
    assert abs(classification_metrics(y_true, y_pred)["balanced_accuracy"] - np.nanmean(rec)) < 1e-12
    assert abs(np.nanmean(rec) - 0.75) < 1e-12
