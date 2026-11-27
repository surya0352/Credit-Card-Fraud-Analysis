-- Run as a privileged user (SYS/SYSTEM) in the pluggable DB (XEPDB1) ONCE:
--   CREATE USER fraud_user IDENTIFIED BY "yourpass" QUOTA UNLIMITED ON USERS;
--   GRANT CREATE SESSION, CREATE TABLE, CREATE VIEW TO fraud_user;
-- Then connect as fraud_user and run this file.

CREATE TABLE transactions (
    txn_id     NUMBER(10)       PRIMARY KEY,
    txn_time   NUMBER(12,2)     NOT NULL,      -- seconds since first transaction
    txn_hour   NUMBER(2)        NOT NULL,      -- 0-23
    txn_day    NUMBER(2)        NOT NULL,      -- 1 or 2
    v1  BINARY_DOUBLE, v2  BINARY_DOUBLE, v3  BINARY_DOUBLE, v4  BINARY_DOUBLE,
    v5  BINARY_DOUBLE, v6  BINARY_DOUBLE, v7  BINARY_DOUBLE, v8  BINARY_DOUBLE,
    v9  BINARY_DOUBLE, v10 BINARY_DOUBLE, v11 BINARY_DOUBLE, v12 BINARY_DOUBLE,
    v13 BINARY_DOUBLE, v14 BINARY_DOUBLE, v15 BINARY_DOUBLE, v16 BINARY_DOUBLE,
    v17 BINARY_DOUBLE, v18 BINARY_DOUBLE, v19 BINARY_DOUBLE, v20 BINARY_DOUBLE,
    v21 BINARY_DOUBLE, v22 BINARY_DOUBLE, v23 BINARY_DOUBLE, v24 BINARY_DOUBLE,
    v25 BINARY_DOUBLE, v26 BINARY_DOUBLE, v27 BINARY_DOUBLE, v28 BINARY_DOUBLE,
    amount     NUMBER(12,2)     NOT NULL,
    is_fraud   NUMBER(1)        NOT NULL CHECK (is_fraud IN (0, 1))
);

CREATE INDEX idx_txn_time  ON transactions (txn_time);
CREATE INDEX idx_txn_fraud ON transactions (is_fraud);

-- After loading with:  python src/02_load_to_oracle.py
-- Quick check:
-- SELECT COUNT(*) AS total, SUM(is_fraud) AS frauds,
--        ROUND(100 * AVG(is_fraud), 4) AS fraud_pct
-- FROM transactions;
