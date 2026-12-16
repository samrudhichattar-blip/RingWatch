"""
Reads accounts + transactions from PostgreSQL, finds groups, scores them with the LATEST model and saves suspicious
groups into ring / ring_member / alert (with plain-language reasons).

* 'seed' groups are the historical cases the model learned from, so they are not new alerts.
* Analyst decisions live in analyst_label (keyed by group_key) and are re-applied after every run.

Run:  python -m backend.detection.run_detection
"""
import json

from psycopg2.extras import execute_values

from backend.db.conn import connect
from backend.detection.graph_features import FEATURES, build_features, load_from_db
from backend.ml.feedback import assign_splits, load_latest

LABELS = {
    "size": "accounts in group", "avg_age_days": "average account age (days)", "pct_new_accounts": "share of accounts under 30 days old",
    "avg_kyc": "average KYC level", "max_device_share": "accounts sharing one device", "max_identifier_share": "accounts sharing one phone/IP",
    "n_devices": "distinct devices", "total_txns": "total transactions", "internal_txns": "transfers between group members",
    "internal_amount": "total amount moved inside group", "avg_internal_amount": "average internal transfer",
    "span_hours": "hours the internal activity spans", "internal_txn_per_hour": "internal transfers per hour",
    "n_fast_cycles": "money cycles closed within a day", "top_receiver_share": "share of internal money going into one account",
    "internal_ratio": "share of activity that stays inside the group",
}


def severity(score):
    return "HIGH" if score >= 0.8 else "MEDIUM" if score >= 0.6 else "LOW"


def explain(row, typical, spread, top=3):
    """Top features where this group is furthest from a typical (not flagged) group. Simple and transparent; SHAP comes later."""
    dev = ((row - typical) / spread).abs().sort_values(ascending=False)
    return [{"feature": f, "value": round(float(row[f]), 2), "typical": round(float(typical[f]), 2),
             "text": f"{LABELS[f]}: {row[f]:.1f} (typical group: {typical[f]:.1f})"} for f in dev.index[:top] if dev[f] > 1]


def fetch_decisions(cur):
    cur.execute("SELECT group_key, decision, decided_by, decided_at FROM analyst_label")
    return {r[0]: r[1:] for r in cur.fetchall()}


def detect(threshold=0.5):
    feats, grp = build_features(load_from_db())
    model, meta = load_latest()
    feats["split"] = assign_splits(feats)
    cand = feats[feats["split"] != "seed"].copy()                       # new groups (pool + held-out test)
    X = cand[FEATURES]
    cand["score"] = model.predict_proba(X)[:, 1]

    members = {}
    for acc, g in grp.items(): members.setdefault(g, []).append(acc)

    conn = connect()
    try:
        with conn, conn.cursor() as cur:
            decisions = fetch_decisions(cur)
            flagged = cand[(cand["score"] >= threshold) | cand["group_key"].isin(decisions)]
            normal = X[~X.index.isin(flagged.index)]
            typical, spread = normal.median(), normal.std() + 1e-9
            cur.execute("TRUNCATE alert, ring_member, ring RESTART IDENTITY CASCADE")   # rings are rebuilt, decisions are kept
            for idx, r in flagged.sort_values("score", ascending=False).iterrows():
                key = int(r["group_key"]); dec = decisions.get(key)
                cur.execute("INSERT INTO ring (size, risk_score, group_key, status) VALUES (%s,%s,%s,%s) RETURNING ring_id",
                            (int(r["size"]), round(float(r["score"]), 4), key, "NEW" if not dec else "CONFIRMED" if dec[0] == "FRAUD" else "DISMISSED"))
                ring_id = cur.fetchone()[0]
                execute_values(cur, "INSERT INTO ring_member (ring_id, account_id) VALUES %s", [(ring_id, a) for a in members[int(r["group"])]])
                cur.execute("INSERT INTO alert (ring_id, severity, reasons, decision, decided_by, decided_at) VALUES (%s,%s,%s,%s,%s,%s)",
                            (ring_id, severity(r["score"]), json.dumps(explain(X.loc[idx], typical, spread)), *(dec if dec else (None, None, None))))
    finally:
        conn.close()
    return {"groups_scored": len(cand), "rings_flagged": len(flagged), "threshold": threshold, "model_version": meta["version"]}


if __name__ == "__main__":
    print(detect())
