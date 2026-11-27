-- Fraud rules using SQL window functions.
-- Needs: transactions (01) and rule_thresholds (02).

CREATE OR REPLACE VIEW vw_txn_features AS
SELECT
    t.*,
    -- VELOCITY: other transactions in the previous 60 seconds
    COUNT(*) OVER (
        ORDER BY t.txn_time
        RANGE BETWEEN 60 PRECEDING AND CURRENT ROW
    ) - 1                                         AS txn_last_60s,
    -- gap in seconds since the previous transaction
    t.txn_time - LAG(t.txn_time) OVER (ORDER BY t.txn_time, t.txn_id) AS secs_since_prev,
    -- amount compared with the running average of the previous 100 transactions
    t.amount / NULLIF(
        AVG(t.amount) OVER (
            ORDER BY t.txn_time, t.txn_id
            ROWS BETWEEN 100 PRECEDING AND 1 PRECEDING
        ), 0)                                     AS amount_vs_recent_avg
FROM transactions t;


CREATE OR REPLACE VIEW vw_flagged_transactions AS
SELECT
    f.txn_id, f.txn_time, f.txn_hour, f.txn_day, f.amount, f.is_fraud,
    f.txn_last_60s, f.secs_since_prev, f.amount_vs_recent_avg,

    CASE WHEN f.amount >= th.amount_hi THEN 1 ELSE 0 END               AS r1_high_amount,
    CASE WHEN f.txn_last_60s >= th.burst_hi THEN 1 ELSE 0 END          AS r2_burst,
    CASE WHEN f.txn_hour BETWEEN th.odd_hour_start AND th.odd_hour_end
         THEN 1 ELSE 0 END                                              AS r3_odd_hour,
    CASE WHEN ( (CASE WHEN f.v14 <= th.v14_lo THEN 1 ELSE 0 END)
              + (CASE WHEN f.v12 <= th.v12_lo THEN 1 ELSE 0 END)
              + (CASE WHEN f.v10 <= th.v10_lo THEN 1 ELSE 0 END)
              + (CASE WHEN f.v17 <= th.v17_lo THEN 1 ELSE 0 END)
            ) >= th.min_feature_hits THEN 1 ELSE 0 END                  AS r4_pattern
FROM vw_txn_features f
CROSS JOIN rule_thresholds th;


CREATE OR REPLACE VIEW vw_fraud_alerts AS
SELECT
    x.*,
    (r1_high_amount + r2_burst + r3_odd_hour + r4_pattern) AS rules_triggered,
    CASE WHEN (r1_high_amount + r2_burst + r3_odd_hour + r4_pattern) >= 1
         THEN 1 ELSE 0 END                                  AS flag_any,
    CASE WHEN (r1_high_amount + r2_burst + r3_odd_hour + r4_pattern) >= 2
         THEN 1 ELSE 0 END                                  AS flag_2plus
FROM vw_flagged_transactions x;

-- Top suspicious transactions
-- SELECT * FROM vw_fraud_alerts WHERE flag_2plus = 1 ORDER BY rules_triggered DESC, amount DESC FETCH FIRST 20 ROWS ONLY;
