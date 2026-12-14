"""Headline numbers quoted in the README are the ones in the committed result tables."""
import pandas as pd

from conftest import TABLES


def cell(df, key_col, key, col):
    return str(df.loc[df[key_col] == key, col].iloc[0]).split()[0]


def test_continual_learning_headlines():
    b = pd.read_csv(TABLES / "leaderboard_P3.csv")
    assert cell(b, "method", "iCaRL", "Macro-F1") == "0.679"
    assert cell(b, "method", "iCaRL", "Bal.Acc") == "0.838"
    assert cell(b, "method", "iCaRL", "Rec Misalign") == "0.852"
    assert cell(b, "method", "SLDA", "Macro-F1") == "0.667"
    assert cell(b, "method", "Joint-LGBM", "Macro-F1") == "0.697"


def test_few_shot_and_deployment_headlines():
    f = pd.read_csv(TABLES / "fewshot_test.csv")
    lgbm = f[(f.Setting == "FS2") & (f.Method == "LightGBM (A+H)")].iloc[0]
    assert round(lgbm["macro-F1"], 3) == 0.825 and round(lgbm["Accuracy"], 3) == 0.938
    m = pd.read_csv(TABLES / "mlops_benchmark.csv")
    assert round(float(m.loc[m.model == "XGBoost (A)", "macro_f1"].iloc[0]), 3) == 0.733


def test_no_random_split_results_committed():
    for p in TABLES.glob("*.csv"):
        d = pd.read_csv(p)
        if "protocol" in d.columns:
            assert "P1" not in set(d["protocol"].astype(str)), p.name
