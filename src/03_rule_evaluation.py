"""Phase 3: evaluate the rule-based detector on the held-out TEST split.

Run:  python src/03_rule_evaluation.py
"""
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

try:
    from . import config
    from .prepare import load_clean, split
    from .rules import apply_rules, learn_thresholds
except ImportError:
    import config
    from prepare import load_clean, split
    from rules import apply_rules, learn_thresholds


RULE_DETECTORS = [
    ("r1_high_amount", "R1 High amount"),
    ("r2_burst", "R2 Burst (velocity)"),
    ("r3_odd_hour", "R3 Odd hour (1-5)"),
    ("r4_pattern", "R4 Feature pattern"),
    ("flag_any", "Any rule"),
    ("flag_2plus", "2+ rules"),
]


def metrics(y, pred, name: str) -> dict:
    """Compute confusion matrix counts and precision/recall/F1 for one detector."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "detector": name,
        "flagged": int(pred.sum()),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred, zero_division=0), 4),
    }


def format_oracle_thresholds_sql(th: dict) -> str:
    """Render an Oracle SQL snippet populated with the learned thresholds."""
    return (
        "-- Auto-generated from data/output/rule_thresholds.json\n"
        "TRUNCATE TABLE rule_thresholds;\n"
        "INSERT INTO rule_thresholds VALUES (\n"
        f"    {th['amount_hi']:.4f},   -- amount_hi\n"
        f"    {th['burst_hi']:.4f},   -- burst_hi\n"
        f"    {th['odd_hour_start']}, {th['odd_hour_end']},   -- odd hours\n"
        f"    {th['V14_lo']:.4f},   -- v14_lo\n"
        f"    {th['V12_lo']:.4f},   -- v12_lo\n"
        f"    {th['V10_lo']:.4f},   -- v10_lo\n"
        f"    {th['V17_lo']:.4f},   -- v17_lo\n"
        f"    {th['min_feature_hits']}\n"
        ");\n"
        "COMMIT;\n"
    )


def main():
    df = load_clean()
    train, _, test = split(df)

    th = learn_thresholds(train)
    print("Learned thresholds (from TRAIN only):")
    print(json.dumps(th, indent=2))
    (config.OUT_DIR / "rule_thresholds.json").write_text(json.dumps(th, indent=2))
    (config.OUT_DIR / "rule_thresholds_oracle.sql").write_text(
        format_oracle_thresholds_sql(th)
    )

    scored = apply_rules(test, th)
    y = scored["Class"]

    rows = [metrics(y, scored[col], name) for col, name in RULE_DETECTORS]
    result = pd.DataFrame(rows)
    print("\nRule performance on TEST split:")
    print(result.to_string(index=False))
    result.to_csv(config.OUT_DIR / "rule_results.csv", index=False)

    best = result.sort_values("f1", ascending=False).iloc[0]["detector"]
    name_to_col = {name: col for col, name in RULE_DETECTORS}
    cm = confusion_matrix(y, scored[name_to_col[best]], labels=[0, 1])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred normal", "Pred fraud"],
        yticklabels=["Actual normal", "Actual fraud"],
    )
    plt.title(f"Confusion matrix - {best}")
    plt.savefig(config.FIG_DIR / "rules_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nBest rule detector by F1: {best}")


if __name__ == "__main__":
    main()
