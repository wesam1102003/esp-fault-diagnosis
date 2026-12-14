"""Shared fixtures. The label and pump vectors are rebuilt from the committed per-pump class counts,
so the tests need neither the ESPset download nor the feature cache."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TABLES = ROOT / "results" / "tables"


@pytest.fixture(scope="session")
def counts():
    return pd.read_csv(TABLES / "dataset_pump_by_class.csv").set_index("esp_id")


@pytest.fixture(scope="session")
def labels(counts):
    """y (class index in espcl.metrics.CLASS_NAMES order) and esp (pump id) for all 6,032 spectra."""
    from espcl.metrics import CLASS_NAMES
    y, esp = [], []
    for pump, row in counts.iterrows():
        for c, name in enumerate(CLASS_NAMES):
            y += [c] * int(row[name]); esp += [pump] * int(row[name])
    return np.array(y), np.array(esp)
