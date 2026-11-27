-- One-row table that stores the rule thresholds.
-- Values populated from data/output/rule_thresholds.json, created by
-- python src/03_rule_evaluation.py (learned on the TRAIN split only).

CREATE TABLE rule_thresholds (
    amount_hi        NUMBER,    -- R1: amount at or above this is "high"
    burst_hi         NUMBER,    -- R2: txns in previous 60s at or above this is a burst
    odd_hour_start   NUMBER,    -- R3: start hour (inclusive)
    odd_hour_end     NUMBER,    -- R3: end hour (inclusive)
    v14_lo           NUMBER,    -- R4: fraud tends to have very LOW values
    v12_lo           NUMBER,
    v10_lo           NUMBER,
    v17_lo           NUMBER,
    min_feature_hits NUMBER     -- R4: how many features must be below their limit
);

INSERT INTO rule_thresholds VALUES (
    1454.6469,   -- amount_hi
    231.0000,    -- burst_hi
    1, 5,        -- odd hours
    -2.6623,     -- v14_lo
    -2.9943,     -- v12_lo
    -2.0327,     -- v10_lo
    -1.3249,     -- v17_lo
    2
);
COMMIT;
