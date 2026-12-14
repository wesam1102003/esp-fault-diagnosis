"""The dataset facts quoted in the README match the committed per-pump table."""
import numpy as np


def test_class_totals(counts):
    tot = counts.sum()
    assert tot.to_dict() == {"Normal": 4801, "Unbalance": 576, "Faulty sensor": 295, "Rubbing": 290, "Misalignment": 70}
    assert int(tot.sum()) == 6032
    assert round(tot.max() / tot.min(), 1) == 68.6


def test_pumps_per_class(counts):
    present = (counts > 0).sum().to_dict()
    assert present == {"Normal": 11, "Unbalance": 11, "Faulty sensor": 7, "Rubbing": 7, "Misalignment": 2}
    assert sorted(counts.index[counts["Misalignment"] > 0]) == [4, 9]


def test_labels_fixture(labels):
    y, esp = labels
    assert len(y) == len(esp) == 6032
    assert set(np.unique(esp)) == set(range(11))
