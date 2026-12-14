"""Leakage-aware cross-validation: no pump is ever shared between training/validation and test."""
import numpy as np
import pytest

from espcl import splits

MIS = 4  # Misalignment class index


@pytest.fixture(scope="module")
def protocols(labels):
    y, esp = labels
    return splits.all_protocols(y, esp, seed=0)


def test_only_pump_held_out_protocols(protocols):
    assert "P1" not in protocols
    assert {"P2", "P2R", "P3", "P4", "P5_10", "P5_25", "P5_50", "P7_5shot", "P8"} <= set(protocols)


def test_no_pump_overlap_in_any_fold(protocols, labels):
    _, esp = labels
    n = 0
    for name, folds in protocols.items():
        for f in folds:
            assert splits.check_no_leakage(f, esp)
            train = set(esp[f["train"]]) | set(esp[f["val"]])
            assert not train & set(esp[f["test"]]), name
            n += 1
    assert n > 50


def test_p3_leave_one_pump_out(protocols, labels):
    _, esp = labels
    folds = protocols["P3"]
    assert len(folds) == 11
    tested = [tuple(sorted(set(esp[f["test"]]))) for f in folds]
    assert sorted(tested) == [(p,) for p in range(11)]
    allt = np.concatenate([f["test"] for f in folds])
    assert len(allt) == len(np.unique(allt)) == len(esp)  # every spectrum tested exactly once


def test_p2_keeps_misalignment_pumps_apart(protocols, labels):
    _, esp = labels
    folds = protocols["P2"]
    assert len(folds) == 4
    for f in folds:
        test_pumps = set(esp[f["test"]])
        assert not {4, 9} <= test_pumps
    assert sum(bool({4, 9} & set(esp[f["test"]])) for f in folds) == 2


def test_p4_minority_guaranteed(protocols, labels):
    y, esp = labels
    for f in protocols["P4"]:
        assert len(set(esp[f["test"]])) == 3
        assert (y[f["test"]] == MIS).any()
        assert (y[f["train"]] == MIS).any()


def test_p7_calibration_disjoint_from_test(protocols, labels):
    _, esp = labels
    for f in protocols["P7_5shot"]:
        assert not set(f["calib"]) & set(f["test"])
        assert set(esp[f["calib"]]) <= set(esp[f["test"]])  # shots come from the held-out pump


def test_splits_are_deterministic(labels):
    y, esp = labels
    a, b = splits.all_protocols(y, esp, seed=0), splits.all_protocols(y, esp, seed=0)
    for k in a:
        for fa, fb in zip(a[k], b[k]):
            assert np.array_equal(fa["test"], fb["test"]) and np.array_equal(fa["train"], fb["train"])
