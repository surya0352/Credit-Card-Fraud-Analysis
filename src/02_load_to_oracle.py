"""Phase 2a: load the cleaned CSV into Oracle (after running sql/01_create_table.sql).

Set credentials first (PowerShell):
  $env:ORACLE_USER="fraud_user"; $env:ORACLE_PASSWORD="yourpass"
  $env:ORACLE_DSN="localhost:1521/XEPDB1"
Run:  python src/02_load_to_oracle.py
"""
import oracledb
import pandas as pd

try:
    from .config import CLEAN_CSV, ORACLE_DSN, ORACLE_PASSWORD, ORACLE_USER, V_COLS
except ImportError:
    from config import CLEAN_CSV, ORACLE_DSN, ORACLE_PASSWORD, ORACLE_USER, V_COLS

BATCH = 5000


def main():
    if not CLEAN_CSV.exists():
        raise FileNotFoundError(
            f"{CLEAN_CSV} not found. Run notebooks/01_eda_and_cleaning.py first."
        )

    df = pd.read_csv(CLEAN_CSV)
    if "hour" not in df:
        df["hour"] = ((df["Time"] // 3600) % 24).astype(int)
    if "day" not in df:
        df["day"] = (df["Time"] // 86400).astype(int) + 1

    cols = ["txn_id", "Time", "hour", "day"] + V_COLS + ["Amount", "Class"]
    df = df[cols]
    ora_cols = ["txn_id", "txn_time", "txn_hour", "txn_day"] + V_COLS + ["amount", "is_fraud"]
    sql = (
        f"INSERT INTO transactions ({', '.join(ora_cols)}) "
        f"VALUES ({', '.join(f':{i + 1}' for i in range(len(ora_cols)))})"
    )

    with oracledb.connect(user=ORACLE_USER, password=ORACLE_PASSWORD, dsn=ORACLE_DSN) as con:
        cur = con.cursor()
        cur.execute("SELECT COUNT(*) FROM transactions")
        if cur.fetchone()[0] > 0:
            print("Table already has rows. Run: TRUNCATE TABLE transactions; first.")
            return
        rows = df.astype(object).where(df.notna(), None).values.tolist()
        for i in range(0, len(rows), BATCH):
            cur.executemany(sql, rows[i : i + BATCH])
            print(f"Loaded {min(i + BATCH, len(rows))}/{len(rows)}")
        con.commit()
        cur.execute("SELECT COUNT(*), SUM(is_fraud) FROM transactions")
        print("Rows, frauds in Oracle:", cur.fetchone())


if __name__ == "__main__":
    main()
