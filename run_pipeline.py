"""Run Phases 1, 3, 4, and 5 end-to-end on data/raw/creditcard.csv."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "data" / "raw" / "creditcard.csv"

STEPS = [
    ("Phase 1: EDA & Cleaning", ROOT / "notebooks" / "01_eda_and_cleaning.py"),
    ("Phase 3: Rule Evaluation", ROOT / "src" / "03_rule_evaluation.py"),
    ("Phase 4: ML Models", ROOT / "src" / "04_ml_models.py"),
    ("Phase 5: Power BI Export", ROOT / "src" / "05_export_for_powerbi.py"),
]


def main() -> int:
    if not RAW_CSV.exists():
        print(
            f"ERROR: Dataset not found at {RAW_CSV}.\n"
            "Download Kaggle's Credit Card Fraud Detection dataset (creditcard.csv) "
            "and place it in data/raw/creditcard.csv before running the pipeline.",
            file=sys.stderr,
        )
        return 1

    for label, script in STEPS:
        print(f"\n=== {label} ({script.relative_to(ROOT)}) ===")
        subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)

    print("\nPipeline complete. Outputs saved under data/output/, models/, and docs/figures/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
