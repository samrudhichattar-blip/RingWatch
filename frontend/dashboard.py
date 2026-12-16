"""
RingWatch analyst dashboard (Streamlit). Talks to the FastAPI backend.

Terminal 1:  uvicorn backend.api.main:app --reload
Terminal 2:  streamlit run frontend/dashboard.py
"""
import os

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.getenv("RINGWATCH_API", "http://127.0.0.1:8000")
st.set_page_config(page_title="RingWatch", page_icon="🕸️", layout="wide")


def api(method, path, **kw):
    r = requests.request(method, API + path, timeout=120, **kw)
    r.raise_for_status()
    return r.json()


def ring_graph(detail):
    """Accounts as dots, money flow as arrows. Thicker arrow = more transfers. Darker dot = newer account."""
    G = nx.DiGraph()
    members = {m["account_id"]: m for m in detail["members"]}
    G.add_nodes_from(members)
    for e in detail["edges"]:
        G.add_edge(e["source"], e["target"], **e)
    pos = nx.spring_layout(G, seed=7, k=1.2)
    ref = max((pd.Timestamp(e["last_ts"]) for e in detail["edges"]), default=pd.Timestamp.now())
    ages = {a: (ref - pd.Timestamp(m["created_at"])).days for a, m in members.items()}

    fig = go.Figure()
    for u, v, e in G.edges(data=True):
        fig.add_annotation(x=pos[v][0], y=pos[v][1], ax=pos[u][0], ay=pos[u][1], xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowsize=1.1, standoff=10, arrowwidth=max(1, min(5, e["transfers"])), arrowcolor="rgba(120,120,120,0.55)")
    nodes = list(G.nodes)
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text", text=[str(n) for n in nodes], textposition="top center",
        marker=dict(size=[16 + 3 * G.degree(n) for n in nodes], color=[ages[n] for n in nodes], colorscale="Viridis", showscale=True,
                    colorbar=dict(title="Account age (days)"), line=dict(width=1, color="white")),
        hovertext=[f"Account {n}<br>age {ages[n]} days<br>KYC level {members[n]['kyc_level']}<br>sent {G.out_degree(n)} / received {G.in_degree(n)} links" for n in nodes],
        hoverinfo="text"))
    fig.update_layout(showlegend=False, height=520, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


# ---------------- sidebar ----------------
st.sidebar.title("🕸️ RingWatch")
page = st.sidebar.radio("Page", ["Overview", "Alert queue", "Model"])
analyst = st.sidebar.text_input("Analyst name", "analyst")
st.sidebar.divider()
st.sidebar.caption("Re-score all groups with the latest model. Analyst decisions are kept.")
threshold = st.sidebar.slider("Detection threshold", 0.1, 0.95, 0.5, 0.05)
if st.sidebar.button("Run detection"):
    with st.spinner("Scoring groups..."):
        res = api("POST", "/detect/run", params={"threshold": threshold})
    st.sidebar.success(f"{res['rings_flagged']} rings flagged out of {res['groups_scored']} groups")

try:
    summary = api("GET", "/reports/summary")
except requests.RequestException:
    st.error(f"Cannot reach the API at {API}. Start it with: uvicorn backend.api.main:app --reload")
    st.stop()

# ---------------- overview ----------------
if page == "Overview":
    st.title("Overview")
    by_status = {r["status"]: r for r in summary["by_status"]}
    total = sum(r["rings"] for r in summary["by_status"])
    c = st.columns(4)
    c[0].metric("Rings flagged", total)
    c[1].metric("Awaiting review", by_status.get("NEW", {}).get("rings", 0))
    c[2].metric("Confirmed fraud", by_status.get("CONFIRMED", {}).get("rings", 0))
    c[3].metric("Dismissed", by_status.get("DISMISSED", {}).get("rings", 0))
    if total == 0:
        st.info("No rings yet. Click 'Run detection' in the sidebar.")
    else:
        left, right = st.columns(2)
        with left:
            st.subheader("Alerts by severity")
            st.bar_chart(pd.DataFrame(summary["by_severity"]).set_index("severity"))
        with right:
            st.subheader("Devices shared by the most flagged accounts")
            st.dataframe(pd.DataFrame(summary["top_shared_devices"]), hide_index=True)

# ---------------- model + feedback loop ----------------
elif page == "Model":
    st.title("Model and feedback loop")
    status = api("GET", "/model/status")
    hist = pd.DataFrame(status["history"])
    st.write(f"Analysts have recorded **{status['analyst_decisions']}** decisions. Retraining turns them into training labels, "
             "then measures the new model on held-out groups it has never seen.")
    if st.button("Retrain with analyst decisions", type="primary"):
        with st.spinner("Retraining and re-scoring..."):
            res = api("POST", "/model/retrain", params={"threshold": threshold})
        new, old = res["new"], res["previous"]
        st.success(f"Model v{new['version']} trained on {new['n_train']} groups ({new['n_analyst_labels']} from analysts). "
                   f"AUC {old['roc_auc']} -> {new['roc_auc']}, precision {old['precision']} -> {new['precision']}, recall {old['recall']} -> {new['recall']}")
    if not hist.empty:
        st.subheader("Model versions (scored on held-out groups)")
        st.dataframe(hist[[c for c in ["version", "trained_at", "n_train", "n_analyst_labels", "roc_auc", "precision", "recall", "note"] if c in hist]], hide_index=True)
        if len(hist) > 1:
            st.line_chart(hist.set_index("version")[["roc_auc", "precision", "recall"]])
    img = os.path.join(os.path.dirname(__file__), "..", "docs", "feedback_loop.png")
    if os.path.exists(img):
        st.subheader("Simulation: effect of analyst feedback (mean of 8 runs)")
        st.image(img)
        st.caption("Synthetic data and simulated analysts (5% error). The top-risk queue teaches the model faster than random review.")

# ---------------- alert queue + investigation ----------------
else:
    st.title("Alert queue")
    f1, f2 = st.columns(2)
    status = f1.selectbox("Status", ["All", "NEW", "CONFIRMED", "DISMISSED"])
    min_score = f2.slider("Minimum risk score", 0.0, 1.0, 0.5, 0.05)
    params = {"min_score": min_score, "limit": 500}
    if status != "All": params["status"] = status
    rings = api("GET", "/rings", params=params)
    if not rings:
        st.info("No rings match these filters.")
        st.stop()

    table = pd.DataFrame([{"ring": r["ring_id"], "accounts": r["size"], "risk": float(r["risk_score"]), "severity": r["severity"],
                           "status": r["status"], "main reason": r["reasons"][0]["text"] if r["reasons"] else ""} for r in rings])
    st.dataframe(table, hide_index=True)

    ring_id = st.selectbox("Investigate ring", [r["ring_id"] for r in rings],
                           format_func=lambda i: next(f"Ring {i}  ·  {r['size']} accounts  ·  {r['severity']}  ·  {r['status']}" for r in rings if r["ring_id"] == i))
    d = api("GET", f"/rings/{ring_id}")

    st.subheader(f"Ring {ring_id}")
    g, side = st.columns([3, 2])
    with g:
        st.plotly_chart(ring_graph(d))
    with side:
        st.metric("Risk score", f"{float(d['risk_score']):.3f}", d["severity"], delta_color="off")
        st.markdown("**Why it was flagged**")
        for reason in d["reasons"]:
            st.write("• " + reason["text"])
        st.markdown("**Analyst decision**")
        if d["decision"]:
            st.success(f"Marked {d['decision']} by {d['decided_by']}")
        b1, b2 = st.columns(2)
        if b1.button("Mark FRAUD", type="primary", key=f"f{ring_id}"):
            api("POST", f"/alerts/{d['alert_id']}/decision", json={"decision": "FRAUD", "analyst": analyst}); st.rerun()
        if b2.button("Mark NOT FRAUD", key=f"n{ring_id}"):
            api("POST", f"/alerts/{d['alert_id']}/decision", json={"decision": "NOT_FRAUD", "analyst": analyst}); st.rerun()

    t1, t2 = st.tabs(["Money flow", "Members"])
    t1.dataframe(pd.DataFrame(d["edges"]), hide_index=True)
    t2.dataframe(pd.DataFrame(d["members"]), hide_index=True)
