"""Rule-based fraud detection logic (pandas version of sql/03_fraud_rules.sql).

Thresholds are learned from the TRAIN split only, so the evaluation on the
test split is honest.
"""
import numpy as np
import pandas as pd

# Features known to separate fraud in this dataset (PCA components).
# Fraud tends to have very LOW values on these.
RULE_FEATURES = ["V14", "V12", "V10", "V17"]


def add_burst_count(df: pd.DataFrame, window_sec: int = 60) -> pd.DataFrame:
    """Number of OTHER transactions in the previous `window_sec` seconds.

    Matches the SQL window frame:
      COUNT(*) OVER (ORDER BY txn_time RANGE BETWEEN 60 PRECEDING AND CURRENT ROW) - 1
    """
    df = df.sort_values("Time").reset_index(drop=True)
    t = df["Time"].to_numpy()
    left = np.searchsorted(t, t - window_sec, side="left")
    right = np.searchsorted(t, t, side="right") - 1
    df["txn_last_60s"] = right - left  # excludes the row itself
    return df


def learn_thresholds(train: pd.DataFrame) -> dict:
    """Learn rule thresholds strictly from the training split."""
    normal = train[train["Class"] == 0]
    th = {
        "amount_hi": float(train["Amount"].quantile(0.995)),
        "burst_hi": float(train["txn_last_60s"].quantile(0.99)),
        "odd_hour_start": 1,
        "odd_hour_end": 5,
        "min_feature_hits": 2,
    }
    for feat in RULE_FEATURES:
        th[f"{feat}_lo"] = float(normal[feat].quantile(0.01))
    return th


def apply_rules(df: pd.DataFrame, th: dict) -> pd.DataFrame:
    """Apply R1-R4 fraud rules and composite flags to a transaction dataframe."""
    out = df.copy()
    out["r1_high_amount"] = (out["Amount"] >= th["amount_hi"]).astype(int)
    out["r2_burst"] = (out["txn_last_60s"] >= th["burst_hi"]).astype(int)
    out["r3_odd_hour"] = out["hour"].between(
        th["odd_hour_start"], th["odd_hour_end"]
    ).astype(int)
    hits = sum((out[feat] <= th[f"{feat}_lo"]).astype(int) for feat in RULE_FEATURES)
    out["feature_hits"] = hits
    out["r4_pattern"] = (hits >= th["min_feature_hits"]).astype(int)
    out["rules_triggered"] = out[
        ["r1_high_amount", "r2_burst", "r3_odd_hour", "r4_pattern"]
    ].sum(axis=1)
    out["flag_any"] = (out["rules_triggered"] >= 1).astype(int)
    out["flag_2plus"] = (out["rules_triggered"] >= 2).astype(int)
    return out
