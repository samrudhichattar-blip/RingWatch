"""
RingWatch API.   Run:  uvicorn backend.api.main:app --reload     then open http://127.0.0.1:8000/docs
"""
from typing import Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from psycopg2.extras import RealDictCursor
from pydantic import BaseModel

from backend.db.conn import connect
from backend.detection.run_detection import detect
from backend.elliptic.risk_engine import investigate_wallet
from backend.elliptic.service import (
    get_community_detail,
    get_model_analytics,
    get_network_subgraph,
    get_overview_summary,
    list_communities,
    search_wallets,
)
from backend.ml.feedback import history
from backend.ml.retrain import retrain

app = FastAPI(title="RingWatch", description="Graph-based fraud detection & wallet investigation API")


def get_cur():
    conn = connect()
    try:
        with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            yield cur
    finally:
        conn.close()


class Decision(BaseModel):
    decision: Literal["FRAUD", "NOT_FRAUD"]
    analyst: str = "analyst"


@app.get("/health")
def health(cur=Depends(get_cur)):
    cur.execute("SELECT count(*) AS txns FROM txn")
    return {"status": "ok", **cur.fetchone()}


@app.post("/detect/run")
def run_detection(threshold: float = Query(0.5, ge=0, le=1)):
    """Re-scores every group and replaces the stored rings/alerts."""
    return detect(threshold)


@app.get("/rings")
def list_rings(min_score: float = 0, status: Optional[str] = None, limit: int = Query(50, le=500), offset: int = 0, cur=Depends(get_cur)):
    cur.execute("""SELECT r.ring_id, r.size, r.risk_score, r.status, a.alert_id, a.severity, a.decision, a.reasons
                   FROM ring r JOIN alert a USING (ring_id)
                   WHERE r.risk_score >= %s AND (%s::text IS NULL OR r.status = %s)
                   ORDER BY r.risk_score DESC, r.ring_id LIMIT %s OFFSET %s""", (min_score, status, status, limit, offset))
    return cur.fetchall()


@app.get("/rings/{ring_id}")
def ring_detail(ring_id: int, cur=Depends(get_cur)):
    cur.execute("SELECT r.*, a.alert_id, a.severity, a.reasons, a.decision, a.decided_by, a.decided_at "
                "FROM ring r JOIN alert a USING (ring_id) WHERE ring_id = %s", (ring_id,))
    ring = cur.fetchone()
    if not ring: raise HTTPException(404, "ring not found")
    cur.execute("""SELECT ac.account_id, ac.created_at, ac.kyc_level FROM ring_member m JOIN account ac USING (account_id)
                   WHERE m.ring_id = %s ORDER BY ac.account_id""", (ring_id,))
    ring["members"] = cur.fetchall()
    # graph edges: who sent money to whom inside the ring (aggregated, ready for a graph view)
    cur.execute("""SELECT t.src_account AS source, t.dst_account AS target, count(*) AS transfers, sum(t.amount) AS total_amount,
                          min(t.ts) AS first_ts, max(t.ts) AS last_ts
                   FROM txn t JOIN ring_member s ON s.account_id = t.src_account AND s.ring_id = %s
                              JOIN ring_member d ON d.account_id = t.dst_account AND d.ring_id = %s
                   GROUP BY t.src_account, t.dst_account ORDER BY transfers DESC""", (ring_id, ring_id))
    ring["edges"] = cur.fetchall()
    return ring


@app.post("/alerts/{alert_id}/decision")
def decide(alert_id: int, body: Decision, cur=Depends(get_cur)):
    """Analyst feedback. These decisions become the labels for retraining later."""
    cur.execute("UPDATE alert SET decision=%s, decided_by=%s, decided_at=now() WHERE alert_id=%s RETURNING ring_id",
                (body.decision, body.analyst, alert_id))
    row = cur.fetchone()
    if not row: raise HTTPException(404, "alert not found")
    cur.execute("UPDATE ring SET status=%s WHERE ring_id=%s RETURNING group_key", ("CONFIRMED" if body.decision == "FRAUD" else "DISMISSED", row["ring_id"]))
    key = cur.fetchone()["group_key"]
    cur.execute("""INSERT INTO analyst_label (group_key, decision, decided_by, decided_at) VALUES (%s,%s,%s,now())
                   ON CONFLICT (group_key) DO UPDATE SET decision=EXCLUDED.decision, decided_by=EXCLUDED.decided_by, decided_at=now()""",
                (key, body.decision, body.analyst))
    return {"alert_id": alert_id, "ring_id": row["ring_id"], "decision": body.decision}


@app.get("/reports/summary")
def summary(cur=Depends(get_cur)):
    cur.execute("SELECT status, count(*) AS rings, sum(size) AS accounts FROM ring GROUP BY status ORDER BY status")
    by_status = cur.fetchall()
    cur.execute("SELECT severity, count(*) AS alerts FROM alert GROUP BY severity ORDER BY alerts DESC")
    by_severity = cur.fetchall()
    cur.execute("""SELECT d.device_id, count(DISTINCT ad.account_id) AS flagged_accounts
                   FROM ring_member m JOIN account_device ad USING (account_id) JOIN device d USING (device_id)
                   GROUP BY d.device_id ORDER BY flagged_accounts DESC LIMIT 5""")
    return {"by_status": by_status, "by_severity": by_severity, "top_shared_devices": cur.fetchall()}


@app.get("/model/status")
def model_status(cur=Depends(get_cur)):
    cur.execute("SELECT count(*) AS n FROM analyst_label")
    return {"analyst_decisions": cur.fetchone()["n"], "history": history()}


@app.post("/model/retrain")
def model_retrain(threshold: float = Query(0.5, ge=0, le=1)):
    """Retrain from analyst decisions, then re-score so the queue reflects the new model."""
    result = retrain()
    result["detection"] = detect(threshold)
    return result


# ==================== ELLIPTIC++ INTELLIGENCE ENDPOINTS ====================


@app.get("/elliptic/overview")
def elliptic_overview():
    """High-level KPIs, risk distribution, community stats, and top risk wallets."""
    try:
        return get_overview_summary()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/elliptic/wallets")
def elliptic_wallets(
    q: Optional[str] = Query(None, description="Address substring search"),
    risk_category: Optional[Literal["HIGH", "MEDIUM", "LOW"]] = None,
    community_id: Optional[int] = None,
    dataset_class: Optional[int] = Query(None, ge=1, le=3),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """Search and filter scored Elliptic++ wallets."""
    try:
        return search_wallets(
            q=q,
            risk_category=risk_category,
            community_id=community_id,
            dataset_class=dataset_class,
            limit=limit,
            offset=offset,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/elliptic/wallets/{address}")
def elliptic_wallet_detail(address: str, max_neighbors: int = Query(80, ge=10, le=200)):
    """Full wallet investigation: ML score, risk tier, tree-path explanations, community, and 1-hop graph."""
    clean_addr = address.strip()
    if not clean_addr:
        raise HTTPException(status_code=400, detail="Wallet address must not be empty.")
    try:
        result = investigate_wallet(clean_addr, max_neighbors=max_neighbors)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    if result is None:
        raise HTTPException(status_code=404, detail=f"Wallet '{clean_addr}' not found in Elliptic++ dataset.")
    return result


@app.get("/elliptic/communities")
def elliptic_communities(
    risk_tier: Optional[Literal["HIGH", "MEDIUM", "LOW"]] = None,
    min_size: int = Query(3, ge=1),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """List detected Louvain wallet communities sorted by illicit wallet count."""
    try:
        return list_communities(risk_tier=risk_tier, min_size=min_size, limit=limit, offset=offset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/elliptic/communities/{community_id}")
def elliptic_community_detail(community_id: int, max_nodes: int = Query(100, ge=10, le=250)):
    """Community summary, top member wallets, and internal edges."""
    try:
        detail = get_community_detail(community_id, max_nodes=max_nodes)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Community {community_id} not found.")
    return detail


@app.get("/elliptic/network")
def elliptic_network(
    address: Optional[str] = None,
    community_id: Optional[int] = None,
    risk_category: Optional[Literal["HIGH", "MEDIUM", "LOW"]] = None,
    max_nodes: int = Query(80, ge=10, le=200),
):
    """Graph nodes and edges for interactive Network Explorer."""
    try:
        return get_network_subgraph(
            address=address.strip() if address else None,
            community_id=community_id,
            risk_category=risk_category,
            max_nodes=max_nodes,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/elliptic/model-analytics")
def elliptic_model_analytics():
    """Ablation study, leakage-safe temporal validation, temporal distribution, and feature importances."""
    return get_model_analytics()
