# Credit Card Transaction and Fraud Pattern Analysis

Detect fraudulent credit card transactions with **SQL window-function rules**, evaluate
them with **precision and recall**, then beat them with **machine-learning models**.
Results are shown in a **Power BI** dashboard.

**Stack:** Python (pandas, scikit-learn) | Oracle SQL | Power BI | Git/GitHub

## Dataset
Kaggle: *Credit Card Fraud Detection* (ULB). 284,807 transactions, 492 frauds (0.17%).
Columns: `Time`, `V1-V28` (anonymised PCA features), `Amount`, `Class` (1 = fraud).
Download `creditcard.csv` into `data/raw/` (not committed to Git).

## Project structure
```
notebooks/01_eda_and_cleaning.py   Phase 1: EDA, data-quality checks, cleaning
src/config.py                      Shared paths and Oracle configuration
src/prepare.py                     Data loader and stratified 60/20/20 split
src/rules.py                       Velocity features, threshold learning, rule scoring
src/02_load_to_oracle.py           Phase 2: load cleaned data into Oracle
sql/01_create_table.sql            Table + indexes
sql/02_rule_thresholds.sql         Rule thresholds table
sql/03_fraud_rules.sql             Window-function rules + alert views
sql/04_analysis_and_evaluation.sql KPIs, fraud by hour/amount, precision/recall in SQL
src/03_rule_evaluation.py          Phase 3: honest evaluation of rules on the test split
src/04_ml_models.py                Phase 4: LR, Random Forest, Gradient Boosting (+XGBoost)
src/05_export_for_powerbi.py       Phase 5: one CSV for the dashboard
run_pipeline.py                    Convenience runner for Phases 1, 3, 4, and 5
tests/test_pipeline.py             Unit & end-to-end tests on synthetic data
powerbi/                           .pbix dashboard
docs/figures/                      Charts used in the report
```

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

python notebooks/01_eda_and_cleaning.py     # cleans data, saves charts
python src/03_rule_evaluation.py            # rule metrics + thresholds JSON
python src/04_ml_models.py                  # model comparison + best model
python src/05_export_for_powerbi.py         # Power BI file

# Or run all Python phases at once:
python run_pipeline.py

# Run automated tests:
pytest

# Oracle part (optional but part of the project)
# 1. run sql/01_create_table.sql as fraud_user
# 2. python src/02_load_to_oracle.py
# 3. put values from data/output/rule_thresholds.json into sql/02_rule_thresholds.sql, run it
# 4. run sql/03_fraud_rules.sql and sql/04_analysis_and_evaluation.sql
```

## Method
1. **Clean:** drop duplicates, add `txn_id`, `hour`, `day`, `amount_log`.
2. **Rules:** R1 high amount, R2 burst (transactions in the previous 60 s), R3 odd hour (1-5),
   R4 feature pattern (low V14/V12/V10/V17). Thresholds learned on the train split only.
3. **Evaluate:** stratified 60/20/20 train/validation/test split. Accuracy is ignored because of
   class imbalance; we use precision, recall, F1 and PR-AUC.
4. **Models:** class-weighted Logistic Regression, Random Forest, Gradient Boosting (and optional XGBoost).
   Decision threshold tuned on validation to maximise F1, reported on test.

## Results (on `data/raw/creditcard.csv`, test split)
| Detector | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Best single rule (`R4 Feature pattern`) | 0.4278 | 0.8421 | 0.5674 | - |
| Any rule / 2+ rules | 0.0195 / 0.1408 | 0.8632 / 0.2105 | 0.0382 / 0.1688 | - |
| Logistic Regression | 0.8861 | 0.7368 | 0.8046 | 0.7282 |
| Random Forest | 0.9367 | 0.7789 | 0.8506 | 0.8538 |
| Gradient Boosting | 0.8523 | 0.7895 | 0.8197 | 0.7583 |

Key findings:
1. **Fraud rate:** `0.1667%` (473 frauds across 283,726 cleaned transactions after removing 1,081 duplicates).
2. **Peak fraud hours:** relative hours `2`, `4`, and `3` (median fraud amount `9.82` vs normal `22.0`).
3. **Best model:** `Random Forest` (PR-AUC `0.8538`, F1 `0.8506`), catching `74` of `95` test frauds with only `5` false positives—cutting false alarms dramatically compared to rules while improving precision over `R4 Feature pattern` (`0.9367` vs `0.4278`).

## Key Visuals
| Hourly Fraud Pattern | Top Correlated Features |
|---|---|
| ![Hourly Pattern](docs/figures/hourly_pattern.png) | ![Top Feature Correlation](docs/figures/top_feature_correlation.png) |

| Precision-Recall Curves (Test Split) | Best Model Confusion Matrix (Random Forest) |
|---|---|
| ![PR Curves](docs/figures/pr_curves.png) | ![Random Forest Confusion Matrix](docs/figures/best_model_confusion_matrix.png) |

| Best Rule Confusion Matrix (`R4 Feature pattern`) | Top Model Features |
|---|---|
| ![Rules Confusion Matrix](docs/figures/rules_confusion_matrix.png) | ![Feature Importance](docs/figures/feature_importance.png) |

## Limitations
- `Time` is an offset from the first transaction, so "hour" is relative, not a real clock hour.
- The dataset has no card or customer ID, so velocity is measured across all transactions.
- Features V1-V28 are anonymised, so the rules on them are not business-explainable.

## Author
Suryakant Ray, B.Tech CSE, ABES Engineering College
