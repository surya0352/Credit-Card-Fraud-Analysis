-- Business analysis + rule evaluation (precision / recall) in pure SQL.
-- NOTE: this evaluates on ALL rows. For the honest TEST-split numbers,
-- use python src/03_rule_evaluation.py.

-- 1) Overall KPIs
SELECT COUNT(*)                         AS total_txns,
       SUM(is_fraud)                    AS fraud_txns,
       ROUND(100 * AVG(is_fraud), 4)    AS fraud_rate_pct,
       ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount END), 2) AS fraud_amount
FROM transactions;

-- 2) Fraud rate by hour
SELECT txn_hour,
       COUNT(*)                      AS txns,
       SUM(is_fraud)                 AS frauds,
       ROUND(100 * AVG(is_fraud), 3) AS fraud_rate_pct
FROM transactions
GROUP BY txn_hour
ORDER BY txn_hour;

-- 3) Fraud rate by amount band
SELECT CASE WHEN amount < 10   THEN '0-10'
            WHEN amount < 50   THEN '10-50'
            WHEN amount < 100  THEN '50-100'
            WHEN amount < 500  THEN '100-500'
            WHEN amount < 1000 THEN '500-1000'
            ELSE '1000+' END           AS amount_band,
       COUNT(*)                        AS txns,
       SUM(is_fraud)                   AS frauds,
       ROUND(100 * AVG(is_fraud), 3)   AS fraud_rate_pct
FROM transactions
GROUP BY CASE WHEN amount < 10   THEN '0-10'
              WHEN amount < 50   THEN '10-50'
              WHEN amount < 100  THEN '50-100'
              WHEN amount < 500  THEN '100-500'
              WHEN amount < 1000 THEN '500-1000'
              ELSE '1000+' END
ORDER BY MIN(amount);

-- 4) Precision / recall for each rule (UNPIVOT keeps the query short)
WITH long_flags AS (
    SELECT is_fraud, rule_name, flagged
    FROM vw_fraud_alerts
    UNPIVOT (flagged FOR rule_name IN (
        r1_high_amount AS 'R1 High amount',
        r2_burst       AS 'R2 Burst',
        r3_odd_hour    AS 'R3 Odd hour',
        r4_pattern     AS 'R4 Feature pattern',
        flag_any       AS 'Any rule',
        flag_2plus     AS '2+ rules'))
)
SELECT rule_name,
       SUM(CASE WHEN flagged = 1 AND is_fraud = 1 THEN 1 ELSE 0 END) AS tp,
       SUM(CASE WHEN flagged = 1 AND is_fraud = 0 THEN 1 ELSE 0 END) AS fp,
       SUM(CASE WHEN flagged = 0 AND is_fraud = 1 THEN 1 ELSE 0 END) AS fn,
       SUM(CASE WHEN flagged = 0 AND is_fraud = 0 THEN 1 ELSE 0 END) AS tn,
       ROUND(100 * SUM(CASE WHEN flagged = 1 AND is_fraud = 1 THEN 1 ELSE 0 END)
             / NULLIF(SUM(flagged), 0), 2)                           AS precision_pct,
       ROUND(100 * SUM(CASE WHEN flagged = 1 AND is_fraud = 1 THEN 1 ELSE 0 END)
             / NULLIF(SUM(is_fraud), 0) , 2)                         AS recall_pct
FROM long_flags
GROUP BY rule_name
ORDER BY rule_name;
