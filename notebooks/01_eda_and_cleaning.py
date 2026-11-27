# %% [markdown]
# # 01 - EDA and Cleaning
# Credit Card Transaction and Fraud Pattern Analysis
#
# Run cell by cell in VS Code (each `# %%` is a notebook cell), or run the
# whole file with: python notebooks/01_eda_and_cleaning.py
# Dataset goes in `data/raw/creditcard.csv`.

# %%
import json
import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")

ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path("..")
RAW = ROOT / "data" / "raw" / "creditcard.csv"
CLEAN = ROOT / "data" / "clean" / "transactions_clean.csv"
OUT_DIR = ROOT / "data" / "output"
FIGS = ROOT / "docs" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
CLEAN.parent.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _finalize_plot(fig_path: Path) -> None:
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close()


# %% [markdown]
# ## 1. Load and first look

# %%
if not RAW.exists():
    raise FileNotFoundError(
        f"{RAW} not found. Download Kaggle's creditcard.csv and place it at {RAW}."
    )

df = pd.read_csv(RAW)
print("Shape:", df.shape)
print(df.dtypes.value_counts())
df.head()

# %% [markdown]
# ## 2. Data-quality checks (these go in your data-quality report)

# %%
quality = {
    "rows": len(df),
    "columns": df.shape[1],
    "null_cells": int(df.isnull().sum().sum()),
    "duplicate_rows": int(df.duplicated().sum()),
    "negative_amounts": int((df["Amount"] < 0).sum()),
    "zero_amounts": int((df["Amount"] == 0).sum()),
    "min_time_sec": float(df["Time"].min()),
    "max_time_sec": float(df["Time"].max()),
}
for k, v in quality.items():
    print(f"{k:20s}: {v}")

# %% [markdown]
# ## 3. Class imbalance (the key challenge of this project)

# %%
counts = df["Class"].value_counts()
rate = df["Class"].mean() * 100
print(counts)
print(f"Fraud rate: {rate:.4f}%")

ax = sns.countplot(x="Class", data=df)
ax.set_yscale("log")
ax.set_title("Normal (0) vs Fraud (1) - log scale")
_finalize_plot(FIGS / "class_balance.png")

# %% [markdown]
# ## 4. Amount: fraud vs normal

# %%
amount_stats = df.groupby("Class")["Amount"].describe()
print(amount_stats)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(x="Class", y="Amount", data=df, ax=axes[0], showfliers=False)
axes[0].set_title("Amount by class (no outliers)")
sns.histplot(np.log1p(df["Amount"]), bins=60, ax=axes[1])
axes[1].set_title("log(1 + Amount) distribution")
_finalize_plot(FIGS / "amount_analysis.png")

# %% [markdown]
# ## 5. Time features
# `Time` is seconds since the first transaction (about 2 days of data),
# so we derive hour-of-day and day number.

# %%
df["hour"] = ((df["Time"] // 3600) % 24).astype(int)
df["day"] = (df["Time"] // 86400).astype(int) + 1

hourly = df.groupby("hour").agg(txns=("Class", "size"), frauds=("Class", "sum"))
hourly["fraud_rate_pct"] = hourly["frauds"] / hourly["txns"] * 100
print(hourly.round(3))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
hourly["txns"].plot(kind="bar", ax=axes[0], title="Transactions per hour")
hourly["fraud_rate_pct"].plot(
    kind="bar", ax=axes[1], color="crimson", title="Fraud rate (%) per hour"
)
_finalize_plot(FIGS / "hourly_pattern.png")

# %% [markdown]
# ## 6. Which anonymised features separate fraud best?

# %%
vcols = [c for c in df.columns if c.startswith("V")]
corr = df[vcols + ["Amount", "Class"]].corr()["Class"].drop("Class")
top = corr.abs().sort_values(ascending=False).head(10)
print(corr[top.index].round(3))

corr[top.index].sort_values().plot(
    kind="barh", title="Top 10 features correlated with fraud"
)
_finalize_plot(FIGS / "top_feature_correlation.png")

# %% [markdown]
# ## 7. Cleaning and saving
# - drop duplicate rows
# - sort chronologically and add `txn_id`, `hour`, `day`, `amount_log`
# - keep the original `Time` for window-function (velocity) rules in SQL

# %%
before = len(df)
df = df.drop_duplicates().sort_values("Time").reset_index(drop=True)
duplicates_removed = before - len(df)
print(f"Dropped {duplicates_removed} duplicate rows")

df.insert(0, "txn_id", np.arange(1, len(df) + 1))
df["amount_log"] = np.log1p(df["Amount"])

df.to_csv(CLEAN, index=False)
print("Saved:", CLEAN, df.shape)
final_fraud_rate = float(df["Class"].mean() * 100)
print(f"Final fraud rate: {final_fraud_rate:.4f}%")

eda_summary = {
    "quality": quality,
    "duplicates_removed": int(duplicates_removed),
    "clean_rows": int(len(df)),
    "clean_frauds": int(df["Class"].sum()),
    "final_fraud_rate_pct": round(final_fraud_rate, 4),
    "median_amount_normal": round(float(df.loc[df["Class"] == 0, "Amount"].median()), 2),
    "median_amount_fraud": round(float(df.loc[df["Class"] == 1, "Amount"].median()), 2),
    "peak_fraud_hours": [
        int(h) for h in hourly.sort_values("fraud_rate_pct", ascending=False).head(3).index
    ],
    "top_correlated_features": {k: round(float(v), 4) for k, v in corr[top.index].items()},
}
(OUT_DIR / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2))

# %% [markdown]
# ## Findings to write in your README (fill in after running)
# 1. Fraud rate: ____ %
# 2. Duplicates removed: ____
# 3. Median amount, fraud vs normal: ____ vs ____
# 4. Hours with the highest fraud rate: ____
# 5. Top features separating fraud: ____
