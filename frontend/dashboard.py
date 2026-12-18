"""
RingWatch — Financial Crime & Blockchain Wallet Intelligence Dashboard (Streamlit).

Run backend & frontend:
  Terminal 1:  uvicorn backend.api.main:app --reload
  Terminal 2:  streamlit run frontend/dashboard.py
"""
import json
import os
from datetime import datetime

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.getenv("RINGWATCH_API", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="RingWatch | Graph Fraud Intelligence",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- Dark Navy / Electric Cyan Theme ----------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Manrope', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 15px;
        color: #F1F5F9;
    }
    .stApp {
        background: radial-gradient(circle at top right, #111C38 0%, #0B1020 55%);
        color: #F1F5F9;
    }
    header[data-testid="stHeader"] {
        background-color: rgba(11, 16, 32, 0.85) !important;
        backdrop-filter: blur(8px);
    }
    h1 {
        font-size: 2.1rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.02em;
        color: #F8FAFC !important;
    }
    h2, h3 {
        font-size: 1.28rem !important;
        font-weight: 700 !important;
        color: #E2E8F0 !important;
    }
    p, li, .stCaption, [data-testid="stCaptionContainer"] {
        color: #CBD5E1 !important;
        font-size: 0.96rem !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #0E1629 !important;
        border-right: 1px solid #1E293B;
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label {
        font-size: 1.02rem !important;
        font-weight: 600 !important;
        padding: 6px 10px;
        border-radius: 8px;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background-color: rgba(0, 229, 255, 0.08);
    }
    button[data-baseweb="tab"] {
        font-size: 1rem !important;
        font-weight: 600 !important;
        color: #94A3B8 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #00E5FF !important;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #131D36, #0F172A);
        border: 1px solid rgba(0, 229, 255, 0.18);
        border-radius: 12px;
        padding: 16px 20px;
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #00E5FF !important;
        font-size: 1.85rem !important;
        font-weight: 800 !important;
    }
    .risk-badge {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.86rem;
        letter-spacing: 0.05em;
    }
    .risk-HIGH { background: rgba(255, 77, 79, 0.20); color: #FF6B6B; border: 1px solid #FF4D4F; }
    .risk-MEDIUM { background: rgba(245, 158, 11, 0.20); color: #FBBF24; border: 1px solid #F59E0B; }
    .risk-LOW { background: rgba(16, 185, 129, 0.20); color: #34D399; border: 1px solid #10B981; }
    .info-card {
        background-color: #121A2F;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 14px;
        font-size: 0.98rem;
        line-height: 1.55;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

RISK_COLORS = {"HIGH": "#FF4D4F", "MEDIUM": "#F59E0B", "LOW": "#10B981"}
LABEL_COLORS = {"Illicit": "#FF4D4F", "Licit": "#10B981", "Unknown": "#38BDF8"}
CHART_PALETTE = ["#38BDF8", "#00E5FF", "#F59E0B", "#FF4D4F", "#A78BFA"]


def api_get(path: str, params: dict | None = None):
    r = requests.get(f"{API}{path}", params=params, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


def build_network_figure(nodes: list[dict], edges: list[dict], focus_address: str | None = None, height: int = 560):
    if not nodes:
        return go.Figure()

    G = nx.DiGraph()
    node_map = {n["address"]: n for n in nodes}
    for addr in node_map:
        G.add_node(addr)
    for e in edges:
        if e["source"] in node_map and e["target"] in node_map:
            G.add_edge(e["source"], e["target"])

    pos = nx.spring_layout(G, seed=42, k=1.4 / max(1, len(nodes) ** 0.35))

    edge_x, edge_y = [], []
    for u, v in G.edges():
        edge_x.extend([pos[u][0], pos[v][0], None])
        edge_y.extend([pos[u][1], pos[v][1], None])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1.0, color="rgba(148, 163, 184, 0.35)"),
            hoverinfo="none",
        )
    )

    node_x, node_y, colors, sizes, texts, hovers = [], [], [], [], [], []
    for addr, meta in node_map.items():
        node_x.append(pos[addr][0])
        node_y.append(pos[addr][1])

        risk = meta.get("risk_category")
        cls_lbl = meta.get("dataset_label") or meta.get("class_label") or "Unknown"
        if addr == focus_address:
            colors.append("#00E5FF")
            sizes.append(24)
        elif risk in RISK_COLORS:
            colors.append(RISK_COLORS[risk])
            sizes.append(12 + min(14, int(meta.get("total_degree", 1) ** 0.5) * 2))
        else:
            colors.append(LABEL_COLORS.get(cls_lbl, "#38BDF8"))
            sizes.append(13)

        short = f"{addr[:6]}…{addr[-4:]}" if len(addr) > 12 else addr
        texts.append(short if addr == focus_address or len(nodes) <= 25 else "")
        score_str = f"{meta['risk_score']:.3f}" if "risk_score" in meta else "N/A"
        hovers.append(
            f"<b>{addr}</b><br>"
            f"Label: {cls_lbl}<br>"
            f"Risk: {risk or 'N/A'} ({score_str})<br>"
            f"Degree: {meta.get('total_degree', G.degree(addr))}<br>"
            f"Community: {meta.get('community_id', 'N/A')}"
        )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=texts,
            textposition="top center",
            textfont=dict(color="#E2E8F0", size=10),
            marker=dict(
                size=sizes,
                color=colors,
                line=dict(width=1.5, color="#0B1020"),
            ),
            hovertext=hovers,
            hoverinfo="text",
        )
    )

    fig.update_layout(
        showlegend=False,
        height=height,
        paper_bgcolor="#0B1020",
        plot_bgcolor="#0F172A",
        margin=dict(l=8, r=8, t=8, b=8),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        dragmode="pan",
    )
    return fig


def style_plotly(fig, height: int = 360):
    fig.update_layout(
        height=height,
        paper_bgcolor="#121A2F",
        plot_bgcolor="#121A2F",
        font=dict(color="#F1F5F9", family="Manrope, sans-serif", size=13),
        title_font=dict(color="#F8FAFC", size=16),
        legend=dict(font=dict(color="#E2E8F0", size=12), bgcolor="rgba(18,26,47,0.6)"),
        xaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155", tickfont=dict(color="#CBD5E1")),
        yaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155", tickfont=dict(color="#CBD5E1")),
        margin=dict(l=24, r=24, t=44, b=24),
    )
    return fig


# ---------------- Sidebar ----------------
st.sidebar.markdown("## 🕸️ RingWatch")
st.sidebar.caption("Graph-Based Blockchain Fraud Intelligence (Elliptic++)")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview Dashboard",
        "Network Explorer",
        "Wallet Investigation",
        "Community Intelligence",
        "Model Analytics",
        "Investigation Reports",
    ],
)

if "selected_wallet" not in st.session_state:
    st.session_state["selected_wallet"] = ""

st.sidebar.divider()
st.sidebar.info(
    "**Dataset Scope:** Elliptic++ Actors Dataset (822,942 Bitcoin wallets, 49 time steps). "
    "Research labels only — not bank-confirmed money-mule data."
)

# Connectivity check
try:
    overview = api_get("/elliptic/overview")
except requests.RequestException as exc:
    st.error(
        f"Cannot reach RingWatch API at `{API}`. Start the backend with:\n\n"
        "`uvicorn backend.api.main:app --reload`"
    )
    st.stop()


# ==================== 1. OVERVIEW DASHBOARD ====================
if page == "Overview Dashboard":
    st.title("Overview Dashboard")
    st.caption("Real-time summary of Elliptic++ wallet risk scoring and Louvain community detection.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Wallets Analysed", f"{overview['total_wallets']:,}")
    k2.metric("Flagged Wallets (Med/High)", f"{overview['flagged_wallets']:,}")
    k3.metric("High-Risk Wallets", f"{overview['risk_distribution']['HIGH']:,}")
    k4.metric("High-Risk Communities", f"{overview['communities']['high_risk_communities']:,}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Wallet Risk Distribution")
        rd = overview["risk_distribution"]
        df_rd = pd.DataFrame({"Tier": list(rd.keys()), "Wallets": list(rd.values())})
        fig_rd = px.bar(
            df_rd,
            x="Tier",
            y="Wallets",
            color="Tier",
            color_discrete_map=RISK_COLORS,
            text_auto=",",
        )
        st.plotly_chart(style_plotly(fig_rd, 330), use_container_width=True)

    with c2:
        st.subheader("Elliptic++ Ground-Truth Label Coverage")
        ld = overview["label_distribution"]
        df_ld = pd.DataFrame({"Label": list(ld.keys()), "Wallets": list(ld.values())})
        fig_ld = px.pie(
            df_ld,
            names="Label",
            values="Wallets",
            hole=0.52,
            color="Label",
            color_discrete_map=LABEL_COLORS,
        )
        st.plotly_chart(style_plotly(fig_ld, 330), use_container_width=True)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Top Flagged Wallets (Highest Composite Risk)")
        top_w = pd.DataFrame(overview["top_risk_wallets"])
        cols = [c for c in ["address", "risk_score", "risk_category", "ml_score", "dataset_label", "community_id", "total_degree"] if c in top_w]
        st.dataframe(top_w[cols], hide_index=True, use_container_width=True)
        pick = st.selectbox("Quick-load wallet into Investigation", [""] + top_w["address"].tolist())
        if pick:
            st.session_state["selected_wallet"] = pick
            st.success(f"Selected `{pick}` — switch to **Wallet Investigation** or **Investigation Reports**.")

    with right:
        st.subheader("Top Suspicious Communities")
        top_c = pd.DataFrame(overview["top_communities"])
        if not top_c.empty:
            st.dataframe(
                top_c[["community_id", "size", "illicit_count", "illicit_concentration", "risk_tier"]],
                hide_index=True,
                use_container_width=True,
            )


# ==================== 2. NETWORK EXPLORER ====================
elif page == "Network Explorer":
    st.title("Network Explorer")
    st.caption("Interactive wallet-to-wallet transaction graph. Pan, zoom, and inspect suspicious neighborhoods.")

    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    addr_q = f1.text_input("Center on wallet address (optional)", value=st.session_state.get("selected_wallet", ""))
    risk_filter = f2.selectbox("Risk filter", ["All", "HIGH", "MEDIUM", "LOW"])
    comm_filter = f3.text_input("Community ID (optional)", "")
    max_nodes = f4.slider("Max nodes", 20, 150, 75, 5)

    params = {"max_nodes": max_nodes}
    if addr_q.strip():
        params["address"] = addr_q.strip()
    elif comm_filter.strip().isdigit():
        params["community_id"] = int(comm_filter.strip())
    elif risk_filter != "All":
        params["risk_category"] = risk_filter

    graph_data = api_get("/elliptic/network", params=params)
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])

    if not nodes:
        st.warning("No matching nodes found for this filter.")
    else:
        st.caption(f"Showing **{len(nodes)}** wallets and **{len(edges)}** directed edges. Cyan = focused wallet, Red = HIGH, Amber = MEDIUM, Green = LOW.")
        fig_net = build_network_figure(nodes, edges, focus_address=addr_q.strip() or None, height=580)
        st.plotly_chart(fig_net, use_container_width=True, config={"scrollZoom": True})

        st.subheader("Nodes in Current View")
        df_nodes = pd.DataFrame(nodes)
        show_cols = [c for c in ["address", "risk_score", "risk_category", "dataset_label", "community_id", "in_degree", "out_degree", "total_degree"] if c in df_nodes]
        st.dataframe(df_nodes[show_cols], hide_index=True, use_container_width=True)

        sel = st.selectbox("Inspect node details", df_nodes["address"].tolist())
        if sel and st.button("Open in Wallet Investigation"):
            st.session_state["selected_wallet"] = sel
            st.info(f"Saved `{sel}` — open **Wallet Investigation** from the sidebar.")


# ==================== 3. WALLET INVESTIGATION ====================
elif page == "Wallet Investigation":
    st.title("Wallet Investigation")
    st.caption("Inspect ML score, composite risk tier, tree-path feature drivers, community context, and 1-hop network.")

    col_s1, col_s2 = st.columns([2, 1])
    sample_high = [w["address"] for w in overview["top_risk_wallets"]]
    preset = col_s2.selectbox("Or pick a flagged wallet", [""] + sample_high)
    default_addr = preset or st.session_state.get("selected_wallet") or (sample_high[0] if sample_high else "")
    target_addr = col_s1.text_input("Wallet address", value=default_addr).strip()

    if not target_addr:
        st.info("Enter a wallet address or choose one from the dropdown.")
        st.stop()

    detail = api_get(f"/elliptic/wallets/{target_addr}")
    if detail is None:
        st.error(f"Wallet `{target_addr}` was not found in the Elliptic++ dataset.")
        st.stop()

    st.session_state["selected_wallet"] = target_addr

    tier = detail["risk_category"]
    st.markdown(
        f"### `{detail['address']}` &nbsp; <span class='risk-badge risk-{tier}'>{tier} RISK</span>",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Composite Risk Score", f"{detail['risk_score']:.3f}")
    m2.metric("ML Score (Uncalibrated)", f"{detail['ml_score']:.3f}")
    m3.metric("Dataset Label", detail["dataset_label"])
    m4.metric("Total Degree", f"{detail['degree']['total_degree']:,}")
    m5.metric("Time-Step Records", f"{detail['observations']}")

    st.caption(f"ℹ️ {detail['ml_score_note']}")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Investigation Evidence")
        for ev in detail["evidence"]:
            st.markdown(f"- {ev}")

        if detail["community"]:
            c = detail["community"]
            st.subheader("Community & Component Membership")
            st.markdown(
                f"<div class='info-card'>"
                f"<b>Community #{c['community_id']}</b> (<span class='risk-badge risk-{c['risk_tier']}'>{c['risk_tier']}</span>)<br>"
                f"Component #{c['component_id']} (size {c['component_size']:,})<br>"
                f"{c['summary_text']}<br>"
                f"<i>Note: Community membership is structural context, not proof that all members are illicit.</i>"
                f"</div>",
                unsafe_allow_html=True,
            )

    with right:
        st.subheader("Top Contributing Features (Tree-Path Impact)")
        tf = pd.DataFrame(detail["top_features"])
        if not tf.empty:
            tf_sorted = tf.sort_values("contribution")
            fig_tf = go.Figure(
                go.Bar(
                    x=tf_sorted["contribution"],
                    y=tf_sorted["label"],
                    orientation="h",
                    marker_color=["#FF4D4F" if v >= 0 else "#10B981" for v in tf_sorted["contribution"]],
                    text=[f"{v:+.4f}" for v in tf_sorted["contribution"]],
                    textposition="outside",
                )
            )
            fig_tf.update_layout(xaxis_title="Tree-path contribution to illicit score")
            st.plotly_chart(style_plotly(fig_tf, 380), use_container_width=True)

    st.subheader("1-Hop Ego Network")
    ego_nodes = [{"address": detail["address"], "risk_category": tier, "risk_score": detail["risk_score"], "dataset_label": detail["dataset_label"], "total_degree": detail["degree"]["total_degree"]}]
    ego_nodes.extend(detail["neighbors"])
    fig_ego = build_network_figure(ego_nodes, detail["edges"], focus_address=detail["address"], height=460)
    st.plotly_chart(fig_ego, use_container_width=True, config={"scrollZoom": True})

    if detail["neighbors"]:
        st.subheader(f"Connected Wallets ({len(detail['neighbors'])} sampled)")
        st.dataframe(pd.DataFrame(detail["neighbors"]), hide_index=True, use_container_width=True)


# ==================== 4. COMMUNITY INTELLIGENCE ====================
elif page == "Community Intelligence":
    st.title("Community Intelligence")
    st.caption("Louvain communities detected over the Elliptic++ address-to-address graph. High concentration highlights clusters for analyst triage.")

    c1, c2 = st.columns(2)
    tier_f = c1.selectbox("Community risk tier", ["All", "HIGH", "MEDIUM", "LOW"])
    min_sz = c2.slider("Minimum community size", 3, 100, 5)

    comm_resp = api_get(
        "/elliptic/communities",
        params={"risk_tier": None if tier_f == "All" else tier_f, "min_size": min_sz, "limit": 100},
    )
    items = comm_resp.get("items", [])
    if not items:
        st.info("No communities match these filters.")
        st.stop()

    df_c = pd.DataFrame(items)
    st.dataframe(
        df_c[["community_id", "size", "illicit_count", "licit_count", "unknown_count", "illicit_concentration", "labeled_illicit_rate", "risk_tier"]],
        hide_index=True,
        use_container_width=True,
    )

    sel_cid = st.selectbox("Inspect community", df_c["community_id"].tolist())
    cdetail = api_get(f"/elliptic/communities/{sel_cid}", params={"max_nodes": 100})
    if cdetail:
        s = cdetail["summary"]
        st.subheader(f"Community #{s['community_id']} ({s['risk_tier']} Tier)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Wallets", f"{s['size']:,}")
        m2.metric("Illicit Wallets", f"{s['illicit_count']:,}")
        m3.metric("Illicit Concentration", f"{s['illicit_concentration'] * 100:.1f}%")
        m4.metric("Unknown Wallets", f"{s['unknown_count']:,}")

        left, right = st.columns([3, 2])
        with left:
            st.plotly_chart(
                build_network_figure(cdetail["members"], cdetail["edges"], height=480),
                use_container_width=True,
                config={"scrollZoom": True},
            )
        with right:
            st.subheader("Top Risk Members in Community")
            df_m = pd.DataFrame(cdetail["members"])
            st.dataframe(
                df_m[[c for c in ["address", "risk_score", "risk_category", "dataset_label", "total_degree"] if c in df_m]],
                hide_index=True,
                use_container_width=True,
            )


# ==================== 5. MODEL ANALYTICS ====================
elif page == "Model Analytics":
    st.title("Model Analytics & Research Validation")
    st.caption("Actual evaluation metrics from Elliptic++ wallet-disjoint ablation and leakage-safe chronological temporal validation.")

    analytics = api_get("/elliptic/model-analytics")
    ab_df = pd.DataFrame(analytics["ablation_results"])
    tmp_df = pd.DataFrame(analytics["temporal_validation"])
    dist_df = pd.DataFrame(analytics["temporal_distribution"])
    fi_df = pd.DataFrame(analytics["feature_importance_top20"])

    tab1, tab2, tab3 = st.tabs(["Ablation vs. Temporal Validation", "Feature Importance & Confusion Matrix", "Temporal Distribution"])

    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Wallet-Disjoint Ablation (Baseline)")
            if not ab_df.empty:
                st.dataframe(ab_df[["experiment", "features", "precision", "recall", "f1", "pr_auc", "roc_auc"]], hide_index=True, use_container_width=True)
                fig_ab = px.bar(
                    ab_df.melt(id_vars="experiment", value_vars=["precision", "recall", "f1", "pr_auc", "roc_auc"]),
                    x="variable",
                    y="value",
                    color="experiment",
                    barmode="group",
                    color_discrete_sequence=CHART_PALETTE,
                    title="Wallet-Disjoint Metrics",
                )
                st.plotly_chart(style_plotly(fig_ab, 370), use_container_width=True)

        with col_b:
            st.subheader("Chronological Temporal Validation (T_CUT = 34)")
            if not tmp_df.empty:
                st.dataframe(tmp_df[["experiment", "features", "precision", "recall", "f1", "pr_auc", "roc_auc"]], hide_index=True, use_container_width=True)
                fig_tmp = px.bar(
                    tmp_df.melt(id_vars="experiment", value_vars=["precision", "recall", "f1", "pr_auc", "roc_auc"]),
                    x="variable",
                    y="value",
                    color="experiment",
                    barmode="group",
                    color_discrete_sequence=CHART_PALETTE,
                    title="Future-Time Generalisation (Unseen Wallets t > 34)",
                )
                st.plotly_chart(style_plotly(fig_tmp, 370), use_container_width=True)

        st.subheader("Methodology & Honest Limitations")
        for note in analytics["methodology_notes"]:
            st.markdown(f"- {note}")

    with tab2:
        c1, c2 = st.columns([3, 2])
        with c1:
            st.subheader("Top 20 Feature Importances (Random Forest)")
            if not fi_df.empty:
                fi_s = fi_df.sort_values("importance")
                fig_fi = px.bar(fi_s, x="importance", y="feature", orientation="h", color_discrete_sequence=["#00E5FF"])
                st.plotly_chart(style_plotly(fig_fi, 520), use_container_width=True)
        with c2:
            st.subheader("Temporal Leakage-Safe Combined Confusion Matrix")
            if not tmp_df.empty:
                row = tmp_df[tmp_df["experiment"].str.contains("Subgraph Deg")].iloc[0]
                cm = [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]
                fig_cm = px.imshow(
                    cm,
                    labels=dict(x="Predicted", y="Actual", color="Wallets"),
                    x=["Licit", "Illicit"],
                    y=["Licit", "Illicit"],
                    text_auto=True,
                    color_continuous_scale="Blues",
                )
                st.plotly_chart(style_plotly(fig_cm, 360), use_container_width=True)
                st.caption(f"Evaluated on {int(row['test_wallets']):,} newly appearing wallets in time steps 35–49.")

    with tab3:
        st.subheader("Labeled Wallets Across All 49 Time Steps")
        if not dist_df.empty:
            fig_d = px.bar(
                dist_df.melt(id_vars="Time step", value_vars=["illicit_wallets", "licit_wallets"]),
                x="Time step",
                y="value",
                color="variable",
                color_discrete_map={"illicit_wallets": "#FF4D4F", "licit_wallets": "#10B981"},
                title="Illicit vs. Licit Wallets per Time Step",
            )
            fig_d.add_vline(x=34.5, line_dash="dash", line_color="#00E5FF", annotation_text="Temporal Cutoff (T=34)")
            st.plotly_chart(style_plotly(fig_d, 420), use_container_width=True)


# ==================== 6. INVESTIGATION REPORTS ====================
else:
    st.title("Investigation Reports")
    st.caption("Generate and export structured investigation dossiers for compliance review or portfolio demos.")

    sample_high = [w["address"] for w in overview["top_risk_wallets"]]
    addr_rep = st.text_input(
        "Wallet address for report",
        value=st.session_state.get("selected_wallet") or (sample_high[0] if sample_high else ""),
    ).strip()

    if not addr_rep:
        st.info("Enter a wallet address to generate its investigation report.")
        st.stop()

    detail = api_get(f"/elliptic/wallets/{addr_rep}")
    if detail is None:
        st.error(f"Wallet `{addr_rep}` not found.")
        st.stop()

    ts_now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    comm = detail["community"]
    comm_block = (
        f"- **Community ID:** #{comm['community_id']} ({comm['risk_tier']} risk tier)\n"
        f"- **Component ID:** #{comm['component_id']} (size {comm['component_size']:,})\n"
        f"- **Composition:** {comm['summary_text']}\n"
        if comm
        else "- No community metadata available.\n"
    )
    feat_lines = "\n".join(
        f"- `{f['feature']}` ({f['label']}): value `{f['value']}`, impact `{f['contribution']:+.5f}`"
        for f in detail["top_features"][:8]
    )
    ev_lines = "\n".join(f"- {e}" for e in detail["evidence"])

    md_report = f"""# RingWatch Investigation Dossier
**Generated:** {ts_now}  
**Wallet Address:** `{detail['address']}`  
**Risk Category:** **{detail['risk_category']}** (Composite Score: `{detail['risk_score']:.4f}`)  
**ML Score (Uncalibrated):** `{detail['ml_score']:.4f}`  
**Dataset Label (Elliptic++):** `{detail['dataset_label']}`  

## 1. Evidence Summary
{ev_lines}

## 2. Top Contributing Features (Tree-Path Attribution)
{feat_lines}

## 3. Connected Network & Community Context
- **In-Degree / Out-Degree / Total Degree:** {detail['degree']['in_degree']} / {detail['degree']['out_degree']} / {detail['degree']['total_degree']}
- **Sampled 1-Hop Neighbors:** {detail['neighbor_summary']['sampled_neighbors']} ({detail['neighbor_summary']['illicit_neighbors']} illicit, {detail['neighbor_summary']['licit_neighbors']} licit, {detail['neighbor_summary']['unknown_neighbors']} unknown)
{comm_block}
## 4. Limitations & Disclaimer
- Data comes from the public **Elliptic++ Actors Dataset** (Bitcoin research labels), not bank-confirmed money-mule cases.
- ML score is an uncalibrated Random Forest class-vote average.
- Community membership is a structural signal and does not imply every wallet in the cluster is illicit.
"""

    st.markdown(md_report)

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download Report (Markdown)",
        data=md_report,
        file_name=f"ringwatch_report_{detail['address'][:10]}.md",
        mime="text/markdown",
        type="primary",
    )
    d2.download_button(
        "Download Report (JSON)",
        data=json.dumps(detail, indent=2),
        file_name=f"ringwatch_report_{detail['address'][:10]}.json",
        mime="application/json",
    )
