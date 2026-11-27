"""Shared paths and settings. Edit the Oracle block or set env vars to match your DB."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "creditcard.csv"
CLEAN_CSV = ROOT / "data" / "clean" / "transactions_clean.csv"
OUT_DIR = ROOT / "data" / "output"
FIG_DIR = ROOT / "docs" / "figures"
MODEL_DIR = ROOT / "models"

for p in (OUT_DIR, FIG_DIR, MODEL_DIR):
    p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Oracle connection (use environment variables, never commit passwords)
ORACLE_USER = os.getenv("ORACLE_USER", "fraud_user")
ORACLE_PASSWORD = os.getenv("ORACLE_PASSWORD", "change_me")
ORACLE_DSN = os.getenv("ORACLE_DSN", "localhost:1521/XEPDB1")

V_COLS = [f"V{i}" for i in range(1, 29)]
