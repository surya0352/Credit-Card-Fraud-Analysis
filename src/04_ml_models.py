"""Phase 4: train ML models, tune the decision threshold on VALIDATION,
and report the final numbers on the untouched TEST split.

Run:  python src/04_ml_models.py
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from . import config
    from .prepare import load_clean, split
except ImportError:
    import config
    from prepare import load_clean, split

FEATURES = config.V_COLS + ["amount_log", "hour"]


def best_threshold(y_true, scores) -> float:
    """Return probability threshold that maximises F1 on the validation set."""
    p, r, t = precision_recall_curve(y_true, scores)
    if len(t) == 0:
        return 0.5
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f1)])


def get_models() -> dict:
    """Build candidate classification models."""
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=config.RANDOM_STATE,
            ),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.08,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
    }
    try:  # optional: pip install xgboost
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        )
    except ImportError:
        pass
    return models


def compute_feature_importance(model, X_val, y_val) -> pd.Series:
    """Return top-12 feature importances using native attributes or permutation."""
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=FEATURES).nlargest(12)

    perm = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="average_precision",
        n_repeats=5,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    return pd.Series(perm.importances_mean, index=FEATURES).nlargest(12)


def main():
    df = load_clean()
    train, val, test = split(df)
    Xtr, ytr = train[FEATURES], train["Class"]
    Xva, yva = val[FEATURES], val["Class"]
    Xte, yte = test[FEATURES], test["Class"]

    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)

    results, curves, fitted, test_preds = [], {}, {}, {}
    for name, model in get_models().items():
        print(f"Training {name} ...")
        if name == "XGBoost":
            model.set_params(scale_pos_weight=spw)
        model.fit(Xtr, ytr)

        thr = best_threshold(yva, model.predict_proba(Xva)[:, 1])
        s_te = model.predict_proba(Xte)[:, 1]
        pred = (s_te >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()

        results.append(
            {
                "model": name,
                "PR_AUC": round(average_precision_score(yte, s_te), 4),
                "ROC_AUC": round(roc_auc_score(yte, s_te), 4),
                "threshold": round(thr, 4),
                "precision": round(precision_score(yte, pred, zero_division=0), 4),
                "recall": round(recall_score(yte, pred, zero_division=0), 4),
                "f1": round(f1_score(yte, pred, zero_division=0), 4),
                "TP": int(tp),
                "FP": int(fp),
                "FN": int(fn),
                "TN": int(tn),
            }
        )
        curves[name] = precision_recall_curve(yte, s_te)[:2]
        fitted[name] = (model, thr)
        test_preds[name] = pred

    res = pd.DataFrame(results).sort_values("PR_AUC", ascending=False)
    print("\nModel comparison on TEST split (sorted by PR-AUC):")
    print(res.to_string(index=False))
    res.to_csv(config.OUT_DIR / "model_results.csv", index=False)

    # Precision-recall curves
    plt.figure(figsize=(7, 5))
    for name, (p, r) in curves.items():
        plt.plot(r, p, label=name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curves (test split)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(config.FIG_DIR / "pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Save the best model
    best_row = res.iloc[0].to_dict()
    best_name = best_row["model"]
    model, thr = fitted[best_name]
    joblib.dump(
        {"model": model, "threshold": thr, "features": FEATURES, "model_name": best_name},
        config.MODEL_DIR / "best_model.joblib",
    )
    (config.OUT_DIR / "best_model_summary.json").write_text(json.dumps(best_row, indent=2))
    print(f"\nBest model: {best_name} (saved to models/best_model.joblib)")

    # Confusion matrix for best model
    cm = confusion_matrix(yte, test_preds[best_name], labels=[0, 1])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["Pred normal", "Pred fraud"],
        yticklabels=["Actual normal", "Actual fraud"],
    )
    plt.title(f"Confusion matrix - {best_name}")
    plt.savefig(config.FIG_DIR / "best_model_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Feature importance
    imp = compute_feature_importance(model, Xva, yva)
    imp.sort_values().plot(kind="barh", title=f"Top features - {best_name}")
    plt.savefig(config.FIG_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
