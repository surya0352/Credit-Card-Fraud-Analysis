"""Unit and end-to-end pipeline tests using synthetic transaction data."""
import importlib
import json
import runpy
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config, prepare, rules  # noqa: E402


def _make_synthetic_raw(n_rows: int = 300, n_fraud: int = 30, seed: int = 42) -> pd.DataFrame:
    """Create a small Kaggle-schema DataFrame with separable fraud signals."""
    rng = np.random.default_rng(seed)
    n_norm = n_rows - n_fraud

    times = np.concatenate([
        rng.uniform(0, 172800, size=n_norm),
        rng.uniform(3600, 5 * 3600, size=n_fraud),  # frauds concentrated in odd hours
    ])
    amounts = np.concatenate([
        rng.exponential(50.0, size=n_norm),
        rng.uniform(200.0, 2000.0, size=n_fraud),
    ])
    v_data = rng.normal(0.0, 1.0, size=(n_rows, 28))
    # Give fraud rows distinctly lower V14, V12, V10, V17 values
    for idx in (9, 11, 13, 16):  # V10, V12, V14, V17 (0-indexed)
        v_data[n_norm:, idx] = rng.normal(-5.0, 0.8, size=n_fraud)

    data = {"Time": np.round(times, 2)}
    for i in range(28):
        data[f"V{i + 1}"] = v_data[:, i]
    data["Amount"] = np.round(amounts, 2)
    data["Class"] = np.concatenate([np.zeros(n_norm, dtype=int), np.ones(n_fraud, dtype=int)])

    df = pd.DataFrame(data).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    # Inject 2 duplicate rows to test deduplication
    return pd.concat([df, df.iloc[:2]], ignore_index=True)


def test_add_burst_count_window_and_ties():
    df = pd.DataFrame({"Time": [100.0, 10.0, 40.0, 40.0, 120.0], "Amount": [1, 2, 3, 4, 5]})
    out = rules.add_burst_count(df, window_sec=60)
    assert list(out["Time"]) == [10.0, 40.0, 40.0, 100.0, 120.0]
    # t=10 -> 0; t=40 (tie) -> 2 others (10, 40); t=100 -> 2 (40, 40); t=120 -> 1 (100)
    assert list(out["txn_last_60s"]) == [0, 2, 2, 2, 1]


def test_learn_thresholds_and_apply_rules():
    df = _make_synthetic_raw(n_rows=200, n_fraud=20)
    df["hour"] = ((df["Time"] // 3600) % 24).astype(int)
    df = rules.add_burst_count(df)
    train, _, test = prepare.split(df)

    th = rules.learn_thresholds(train)
    assert set(th.keys()) == {
        "amount_hi",
        "burst_hi",
        "odd_hour_start",
        "odd_hour_end",
        "min_feature_hits",
        "V14_lo",
        "V12_lo",
        "V10_lo",
        "V17_lo",
    }

    scored = rules.apply_rules(test, th)
    expected_cols = {
        "r1_high_amount",
        "r2_burst",
        "r3_odd_hour",
        "feature_hits",
        "r4_pattern",
        "rules_triggered",
        "flag_any",
        "flag_2plus",
    }
    assert expected_cols.issubset(scored.columns)
    assert (scored["flag_any"] >= scored["flag_2plus"]).all()


def test_stratified_split_and_labels():
    df = _make_synthetic_raw(n_rows=250, n_fraud=25).drop_duplicates().reset_index(drop=True)
    train, val, test = prepare.split(df)
    assert len(train) + len(val) + len(test) == len(df)
    assert set(train.index).isdisjoint(val.index)
    assert set(train.index).isdisjoint(test.index)
    assert set(val.index).isdisjoint(test.index)

    labels = prepare.assign_split_labels(df)
    assert set(labels.unique()) == {"train", "val", "test"}
    assert (labels == "train").sum() == len(train)
    assert (labels == "val").sum() == len(val)
    assert (labels == "test").sum() == len(test)


def test_end_to_end_pipeline_with_synthetic_data(tmp_path, monkeypatch):
    raw_csv = tmp_path / "data" / "raw" / "creditcard.csv"
    clean_csv = tmp_path / "data" / "clean" / "transactions_clean.csv"
    out_dir = tmp_path / "data" / "output"
    fig_dir = tmp_path / "docs" / "figures"
    model_dir = tmp_path / "models"
    for d in (raw_csv.parent, clean_csv.parent, out_dir, fig_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    _make_synthetic_raw(n_rows=300, n_fraud=30).to_csv(raw_csv, index=False)

    monkeypatch.setattr(config, "RAW_CSV", raw_csv)
    monkeypatch.setattr(config, "CLEAN_CSV", clean_csv)
    monkeypatch.setattr(config, "OUT_DIR", out_dir)
    monkeypatch.setattr(config, "FIG_DIR", fig_dir)
    monkeypatch.setattr(config, "MODEL_DIR", model_dir)
    monkeypatch.setattr(prepare, "CLEAN_CSV", clean_csv)

    # Phase 1: run EDA & cleaning notebook with paths pointing into tmp_path
    nb_path = ROOT / "notebooks" / "01_eda_and_cleaning.py"
    nb_code = nb_path.read_text(encoding="utf-8").replace(
        'ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path("..")',
        f'ROOT = Path(r"{tmp_path}")',
    )
    temp_nb = tmp_path / "01_eda_and_cleaning.py"
    temp_nb.write_text(nb_code, encoding="utf-8")
    runpy.run_path(str(temp_nb), run_name="__main__")

    assert clean_csv.exists()
    clean_df = pd.read_csv(clean_csv)
    assert len(clean_df) == 300  # 2 duplicates dropped
    assert "txn_id" in clean_df.columns
    assert "amount_log" in clean_df.columns
    assert (out_dir / "eda_summary.json").exists()
    for fig in (
        "class_balance.png",
        "amount_analysis.png",
        "hourly_pattern.png",
        "top_feature_correlation.png",
    ):
        assert (fig_dir / fig).exists()

    # Phase 3: rule evaluation
    mod3 = importlib.import_module("src.03_rule_evaluation")
    mod3.main()
    assert (out_dir / "rule_thresholds.json").exists()
    assert (out_dir / "rule_thresholds_oracle.sql").exists()
    assert (out_dir / "rule_results.csv").exists()
    assert (fig_dir / "rules_confusion_matrix.png").exists()

    # Phase 4: ML models
    mod4 = importlib.import_module("src.04_ml_models")
    mod4.main()
    model_results = pd.read_csv(out_dir / "model_results.csv")
    assert len(model_results) >= 3
    assert (model_dir / "best_model.joblib").exists()
    assert (out_dir / "best_model_summary.json").exists()
    assert (fig_dir / "pr_curves.png").exists()
    assert (fig_dir / "best_model_confusion_matrix.png").exists()
    assert (fig_dir / "feature_importance.png").exists()
    bundle = joblib.load(model_dir / "best_model.joblib")
    assert set(["model", "threshold", "features", "model_name"]).issubset(bundle.keys())

    # Phase 5: Power BI export
    mod5 = importlib.import_module("src.05_export_for_powerbi")
    mod5.main()
    pbi_path = out_dir / "powerbi_transactions.csv"
    assert pbi_path.exists()
    pbi_df = pd.read_csv(pbi_path)
    assert len(pbi_df) == len(clean_df)
    assert set(pbi_df["split"].unique()) == {"train", "val", "test"}
    assert set(pbi_df["result_type"].unique()).issubset({"TP", "FP", "FN", "TN"})
    assert json.loads((out_dir / "best_model_summary.json").read_text())["PR_AUC"] > 0.8
