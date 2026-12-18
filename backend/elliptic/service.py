"""
Phase 4: Fast query & analytics service for Elliptic++ data, communities, risk index,
and model evaluation results.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd
import polars as pl

from backend.elliptic.risk_engine import (
    COMM_SUMMARY_PATH,
    EDGELIST_PATH,
    PROCESSED,
    WALLET_COMM_PATH,
    WALLET_INDEX_PATH,
    class_label_name,
)

ABLATION_CSV = PROCESSED / "ablation_results.csv"
TEMPORAL_CSV = PROCESSED / "temporal_validation_results.csv"
TEMPORAL_DIST_CSV = PROCESSED / "temporal_distribution.csv"
FEAT_IMP_CSV = PROCESSED / "feature_importance.csv"


def _require_index() -> pl.LazyFrame:
    if not WALLET_INDEX_PATH.exists():
        raise FileNotFoundError(
            "wallet_risk_index.parquet not found. Run: python data/real_elliptic/build_wallet_risk_index.py"
        )
    return pl.scan_parquet(WALLET_INDEX_PATH)


@lru_cache(maxsize=1)
def get_overview_summary() -> dict:
    lf = _require_index()

    counts = lf.select([
        pl.len().alias("total_wallets"),
        (pl.col("risk_category") == "HIGH").sum().alias("high_risk"),
        (pl.col("risk_category") == "MEDIUM").sum().alias("medium_risk"),
        (pl.col("risk_category") == "LOW").sum().alias("low_risk"),
        (pl.col("dataset_class") == 1).sum().alias("known_illicit"),
        (pl.col("dataset_class") == 2).sum().alias("known_licit"),
        (pl.col("dataset_class") == 3).sum().alias("unknown_wallets"),
    ]).collect().row(0, named=True)

    flagged = int(counts["high_risk"]) + int(counts["medium_risk"])

    comm_stats = {"total_communities": 0, "high_risk_communities": 0, "medium_risk_communities": 0}
    top_communities = []
    if COMM_SUMMARY_PATH.exists():
        cs = pl.scan_parquet(COMM_SUMMARY_PATH)
        c_agg = cs.select([
            pl.len().alias("total_communities"),
            (pl.col("risk_tier") == "HIGH").sum().alias("high_risk_communities"),
            (pl.col("risk_tier") == "MEDIUM").sum().alias("medium_risk_communities"),
        ]).collect().row(0, named=True)
        comm_stats = {k: int(v) for k, v in c_agg.items()}
        top_communities = (
            cs.filter(pl.col("risk_tier").is_in(["HIGH", "MEDIUM"]))
            .sort(["illicit_count", "illicit_concentration"], descending=True)
            .head(10)
            .collect()
            .to_dicts()
        )

    top_wallets_df = (
        lf.sort(["risk_score", "total_degree"], descending=True)
        .head(15)
        .collect()
    )
    top_wallets = [
        {**r, "dataset_label": class_label_name(r.get("dataset_class"))}
        for r in top_wallets_df.to_dicts()
    ]

    return {
        "total_wallets": int(counts["total_wallets"]),
        "flagged_wallets": flagged,
        "risk_distribution": {
            "HIGH": int(counts["high_risk"]),
            "MEDIUM": int(counts["medium_risk"]),
            "LOW": int(counts["low_risk"]),
        },
        "label_distribution": {
            "Illicit": int(counts["known_illicit"]),
            "Licit": int(counts["known_licit"]),
            "Unknown": int(counts["unknown_wallets"]),
        },
        "communities": comm_stats,
        "top_risk_wallets": top_wallets,
        "top_communities": top_communities,
    }


def search_wallets(
    q: str | None = None,
    risk_category: str | None = None,
    community_id: int | None = None,
    dataset_class: int | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict:
    lf = _require_index()
    if q:
        lf = lf.filter(pl.col("address").str.contains(q.strip(), literal=True))
    if risk_category:
        lf = lf.filter(pl.col("risk_category") == risk_category.upper())
    if community_id is not None:
        lf = lf.filter(pl.col("community_id") == community_id)
    if dataset_class is not None:
        lf = lf.filter(pl.col("dataset_class") == dataset_class)

    total = int(lf.select(pl.len()).collect().item())
    rows = (
        lf.sort(["risk_score", "total_degree"], descending=True)
        .slice(offset, limit)
        .collect()
        .to_dicts()
    )
    for r in rows:
        r["dataset_label"] = class_label_name(r.get("dataset_class"))
    return {"total": total, "items": rows}


def list_communities(
    risk_tier: str | None = None,
    min_size: int = 3,
    limit: int = 50,
    offset: int = 0,
) -> dict:
    if not COMM_SUMMARY_PATH.exists():
        raise FileNotFoundError(
            "community_summaries.parquet not found. Run: python data/real_elliptic/build_graph_intelligence.py"
        )
    lf = pl.scan_parquet(COMM_SUMMARY_PATH).filter(pl.col("size") >= min_size)
    if risk_tier:
        lf = lf.filter(pl.col("risk_tier") == risk_tier.upper())

    total = int(lf.select(pl.len()).collect().item())
    items = (
        lf.sort(["illicit_count", "illicit_concentration", "size"], descending=True)
        .slice(offset, limit)
        .collect()
        .to_dicts()
    )
    return {"total": total, "items": items}


def get_community_detail(community_id: int, max_nodes: int = 100, max_edges: int = 400) -> dict | None:
    if not COMM_SUMMARY_PATH.exists() or not WALLET_COMM_PATH.exists():
        raise FileNotFoundError("Community data not built yet.")

    summary_df = pl.scan_parquet(COMM_SUMMARY_PATH).filter(pl.col("community_id") == community_id).collect()
    if summary_df.height == 0:
        return None
    summary = summary_df.row(0, named=True)

    # Pick top seed members by risk_score, then expand 1-hop within the community so the graph is connected
    seeds_df = (
        _require_index()
        .filter(pl.col("community_id") == community_id)
        .sort(["risk_score", "total_degree"], descending=True)
        .head(min(20, max_nodes))
        .collect()
    )
    seed_addrs = seeds_df["address"].to_list()

    edges = []
    member_addrs = list(seed_addrs)
    if seed_addrs:
        comm_addrs = set(
            pl.scan_parquet(WALLET_COMM_PATH)
            .filter(pl.col("community_id") == community_id)
            .select("address")
            .collect()["address"]
            .to_list()
        )
        hop_edges_df = (
            pl.scan_parquet(EDGELIST_PATH)
            .filter(
                (pl.col("input_address").is_in(seed_addrs) & pl.col("output_address").is_in(comm_addrs))
                | (pl.col("output_address").is_in(seed_addrs) & pl.col("input_address").is_in(comm_addrs))
            )
            .unique()
            .head(max_edges)
            .collect()
        )
        expanded = set(seed_addrs)
        for r in hop_edges_df.iter_rows(named=True):
            expanded.add(r["input_address"])
            expanded.add(r["output_address"])
            if len(expanded) >= max_nodes:
                break
        member_addrs = list(expanded)[:max_nodes]

        member_set = set(member_addrs)
        edge_df = (
            pl.scan_parquet(EDGELIST_PATH)
            .filter(
                pl.col("input_address").is_in(member_set)
                & pl.col("output_address").is_in(member_set)
            )
            .unique()
            .head(max_edges)
            .collect()
        )
        edges = [{"source": r["input_address"], "target": r["output_address"]} for r in edge_df.iter_rows(named=True)]

    members_df = (
        _require_index()
        .filter(pl.col("address").is_in(member_addrs))
        .sort(["risk_score", "total_degree"], descending=True)
        .collect()
    )
    members = [
        {**r, "dataset_label": class_label_name(r.get("dataset_class"))}
        for r in members_df.to_dicts()
    ]

    return {"summary": summary, "members": members, "edges": edges}


def get_network_subgraph(
    address: str | None = None,
    community_id: int | None = None,
    risk_category: str | None = None,
    max_nodes: int = 80,
) -> dict:
    """
    Build a graph payload (nodes + edges) for the Network Explorer page.
    - If address is given: 1-hop ego network around that wallet.
    - Else if community_id is given: top members of that community.
    - Else: top risk wallets (optionally filtered by risk_category) and edges between them.
    """
    if address:
        edge_df = (
            pl.scan_parquet(EDGELIST_PATH)
            .filter((pl.col("input_address") == address) | (pl.col("output_address") == address))
            .unique()
            .head(max_nodes * 2)
            .collect()
        )
        addrs = list({address} | set(edge_df["input_address"].to_list() + edge_df["output_address"].to_list()))[:max_nodes]
        nodes_df = _require_index().filter(pl.col("address").is_in(addrs)).collect()
        if nodes_df.height == 0:
            return {"nodes": [], "edges": []}
        valid_addrs = set(nodes_df["address"].to_list())
        edges = [
            {"source": r["input_address"], "target": r["output_address"]}
            for r in edge_df.iter_rows(named=True)
            if r["input_address"] in valid_addrs and r["output_address"] in valid_addrs
        ]
    elif community_id is not None:
        detail = get_community_detail(community_id, max_nodes=max_nodes, max_edges=max_nodes * 4)
        if not detail:
            return {"nodes": [], "edges": []}
        return {"nodes": detail["members"], "edges": detail["edges"]}
    else:
        lf = _require_index()
        if risk_category:
            lf = lf.filter(pl.col("risk_category") == risk_category.upper())
        nodes_df = lf.sort(["risk_score", "total_degree"], descending=True).head(max_nodes).collect()
        addrs = nodes_df["address"].to_list()
        edge_df = (
            pl.scan_parquet(EDGELIST_PATH)
            .filter(pl.col("input_address").is_in(addrs) & pl.col("output_address").is_in(addrs))
            .unique()
            .head(max_nodes * 4)
            .collect()
        )
        edges = [{"source": r["input_address"], "target": r["output_address"]} for r in edge_df.iter_rows(named=True)]

    nodes = [
        {**r, "dataset_label": class_label_name(r.get("dataset_class"))}
        for r in nodes_df.to_dicts()
    ]
    return {"nodes": nodes, "edges": edges}


def get_model_analytics() -> dict:
    """Return real evaluation tables and feature importances for the Model Analytics page."""
    ablation = pd.read_csv(ABLATION_CSV).round(4).to_dict(orient="records") if ABLATION_CSV.exists() else []
    temporal = pd.read_csv(TEMPORAL_CSV).round(4).to_dict(orient="records") if TEMPORAL_CSV.exists() else []
    temporal_dist = pd.read_csv(TEMPORAL_DIST_CSV).to_dict(orient="records") if TEMPORAL_DIST_CSV.exists() else []
    feat_imp = pd.read_csv(FEAT_IMP_CSV).head(20).round(5).to_dict(orient="records") if FEAT_IMP_CSV.exists() else []

    return {
        "ablation_results": ablation,
        "temporal_validation": temporal,
        "temporal_distribution": temporal_dist,
        "feature_importance_top20": feat_imp,
        "methodology_notes": [
            "Elliptic++ Actors Dataset: 822,942 unique wallets (14,266 illicit, 251,088 licit, 557,588 unknown) and 2,868,964 address-to-address edges across 49 time steps.",
            "Wallet-disjoint split: groups all time-step rows by wallet address so the same wallet never appears in both train and test.",
            "Chronological temporal split (T_CUT = 34): trains on steps 1..34 and evaluates on newly appearing wallets in steps 35..49, removing block-height and lifetime-leakage features.",
            "Limitations: Elliptic++ contains Bitcoin research labels, not bank-confirmed money-mule cases. Model scores are uncalibrated Random Forest vote averages.",
        ],
    }
