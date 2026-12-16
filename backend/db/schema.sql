-- RingWatch schema (PostgreSQL)

CREATE TABLE account (
    account_id   INT PRIMARY KEY,
    created_at   TIMESTAMP NOT NULL,
    kyc_level    SMALLINT NOT NULL DEFAULT 1,
    status       TEXT NOT NULL DEFAULT 'ACTIVE'
);

CREATE TABLE device (
    device_id    INT PRIMARY KEY,
    fingerprint  TEXT NOT NULL
);

CREATE TABLE account_device (
    account_id   INT REFERENCES account(account_id),
    device_id    INT REFERENCES device(device_id),
    PRIMARY KEY (account_id, device_id)
);

-- phone / address / ip etc. (store hashes, never raw PII)
CREATE TABLE identifier (
    identifier_id INT PRIMARY KEY,
    type          TEXT NOT NULL CHECK (type IN ('phone','address','ip','email')),
    value_hash    TEXT NOT NULL
);

CREATE TABLE account_identifier (
    account_id    INT REFERENCES account(account_id),
    identifier_id INT REFERENCES identifier(identifier_id),
    PRIMARY KEY (account_id, identifier_id)
);

CREATE TABLE txn (
    txn_id       BIGINT PRIMARY KEY,
    src_account  INT NOT NULL REFERENCES account(account_id),
    dst_account  INT NOT NULL REFERENCES account(account_id),
    amount       NUMERIC(14,2) NOT NULL CHECK (amount > 0),
    ts           TIMESTAMP NOT NULL,
    channel      TEXT
);
CREATE INDEX idx_txn_src_ts ON txn (src_account, ts);
CREATE INDEX idx_txn_dst_ts ON txn (dst_account, ts);

-- Detected groups (filled by the detection pipeline)
CREATE TABLE ring (
    ring_id      SERIAL PRIMARY KEY,
    detected_at  TIMESTAMP NOT NULL DEFAULT now(),
    size         INT NOT NULL,
    risk_score   NUMERIC(5,4),
    status       TEXT NOT NULL DEFAULT 'NEW',
    group_key    INT                      -- smallest account id in the group (stable across re-runs)
);

CREATE TABLE ring_member (
    ring_id      INT REFERENCES ring(ring_id) ON DELETE CASCADE,
    account_id   INT REFERENCES account(account_id),
    PRIMARY KEY (ring_id, account_id)
);

CREATE TABLE alert (
    alert_id     SERIAL PRIMARY KEY,
    ring_id      INT REFERENCES ring(ring_id) ON DELETE CASCADE,
    severity     TEXT,
    reasons      JSONB,
    decision     TEXT CHECK (decision IN ('FRAUD','NOT_FRAUD')),   -- analyst feedback = future ML labels
    decided_by   TEXT,
    decided_at   TIMESTAMP
);

-- Analyst decisions survive re-runs of detection and become training labels
CREATE TABLE analyst_label (
    group_key    INT PRIMARY KEY,
    decision     TEXT NOT NULL CHECK (decision IN ('FRAUD','NOT_FRAUD')),
    decided_by   TEXT,
    decided_at   TIMESTAMP NOT NULL DEFAULT now()
);

-- Ground truth exists ONLY because the data is synthetic. Used for evaluation, never as a feature.
CREATE TABLE ground_truth (
    account_id   INT PRIMARY KEY REFERENCES account(account_id),
    group_type   TEXT NOT NULL,          -- single / family / business / ring
    true_group   INT,
    is_fraud     BOOLEAN NOT NULL
);
