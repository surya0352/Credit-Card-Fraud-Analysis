"""Phase 5: build one file for Power BI with rule flags + model scores.

Run:  python src/05_export_for_powerbi.py
Then in Power BI: Get Data > Text/CSV > data/output/powerbi_transactions.csv
"""
import json

import joblib
import pandas as pd

try:
    from . import config
    from .prepare import assign_split_labels, load_clean
    from .rules import apply_rules
except ImportError:
    import config
    from prepare import assign_split_labels, load_clean
    from rules import apply_rules


def main():
    df = load_clean()
    df["split"] = assign_split_labels(df)

    th = json.loads((config.OUT_DIR / "rule_thresholds.json").read_text())
    df = apply_rules(df, th)

    bundle = joblib.load(config.MODEL_DIR / "best_model.joblib")
    df["model_score"] = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    df["model_flag"] = (df["model_score"] >= bundle["threshold"]).astype(int)

    df["amount_band"] = pd.cut(
        df["Amount"],
        [-0.01, 10, 50, 100, 500, 1000, 1e9],
        labels=["0-10", "10-50", "50-100", "100-500", "500-1000", "1000+"],
    ).astype(str)
    df["outcome"] = df["Class"].map({1: "Fraud", 0: "Normal"})
    df["result_type"] = "TN"
    df.loc[(df["Class"] == 1) & (df["model_flag"] == 1), "result_type"] = "TP"
    df.loc[(df["Class"] == 0) & (df["model_flag"] == 1), "result_type"] = "FP"
    df.loc[(df["Class"] == 1) & (df["model_flag"] == 0), "result_type"] = "FN"

    keep = [
        "txn_id",
        "split",
        "Time",
        "hour",
        "day",
        "Amount",
        "amount_band",
        "Class",
        "outcome",
        "r1_high_amount",
        "r2_burst",
        "r3_odd_hour",
        "r4_pattern",
        "rules_triggered",
        "flag_any",
        "flag_2plus",
        "model_score",
        "model_flag",
        "result_type",
    ]
    out = config.OUT_DIR / "powerbi_transactions.csv"
    df[keep].to_csv(out, index=False)
    print("Saved", out, df[keep].shape)
    print(df["result_type"].value_counts())
    print(
        "NOTE: model scores on training rows are optimistic. In Power BI, "
        "filter on split = 'test' for unbiased evaluation metrics."
    )


if __name__ == "__main__":
    main()
