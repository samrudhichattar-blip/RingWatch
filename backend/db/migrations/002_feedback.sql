-- Run once on an existing database:
--   psql -h localhost -U ringwatch -d ringwatch -f backend/db/migrations/002_feedback.sql
ALTER TABLE ring ADD COLUMN IF NOT EXISTS group_key INT;     -- smallest account id in the group (stable across re-runs)

CREATE TABLE IF NOT EXISTS analyst_label (
    group_key    INT PRIMARY KEY,
    decision     TEXT NOT NULL CHECK (decision IN ('FRAUD','NOT_FRAUD')),
    decided_by   TEXT,
    decided_at   TIMESTAMP NOT NULL DEFAULT now()
);
