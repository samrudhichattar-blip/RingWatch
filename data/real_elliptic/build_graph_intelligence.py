"""
Phase 2: Graph Intelligence & Community Detection for Elliptic++ Actors Dataset.

Builds the wallet interaction network from AddrAddr_edgelist.parquet, computes:
  1. Connected components (nx.connected_components).
  2. Louvain communities (nx.community.louvain_communities) on non-trivial components (size >= 3).
  3. Per-community illicit/licit/unknown counts, illicit concentration, and suspicion tier.

Important: Connected components and communities are structural groupings, NOT proof that
every wallet inside a community is illicit.

Outputs:
  - data/real_elliptic/processed/wallet_communities.parquet
  - data/real_elliptic/processed/community_summaries.parquet

Run from project root:
  python data/real_elliptic/build_graph_intelligence.py
"""
from pathlib import Path
import time

import networkx as nx
import polars as pl

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"

EDGELIST_FILE = PROCESSED / "AddrAddr_edgelist.parquet"
CLASSES_FILE = PROCESSED / "wallets_classes.parquet"
WALLET_COMM_OUT = PROCESSED / "wallet_communities.parquet"
COMM_SUMMARY_OUT = PROCESSED / "community_summaries.parquet"


def classify_community(size: int, illicit: int, licit: int) -> tuple[str, str]:
    """Assign transparent community suspicion tier without assuming all members are illicit."""
    conc = illicit / size if size > 0 else 0.0
    labeled = illicit + licit
    labeled_rate = illicit / labeled if labeled > 0 else 0.0

    if illicit >= 5 and (conc >= 0.15 or labeled_rate >= 0.30):
        tier = "HIGH"
    elif illicit >= 2 and (conc >= 0.05 or labeled_rate >= 0.10):
        tier = "MEDIUM"
    else:
        tier = "LOW"

    summary = (
        f"{size:,} wallets | {illicit:,} illicit ({conc * 100:.1f}%), "
        f"{licit:,} licit, {size - labeled:,} unknown"
    )
    return tier, summary


def main():
    t0 = time.time()
    print("Loading edge list and wallet classes...")
    edges = pl.read_parquet(EDGELIST_FILE).select(["input_address", "output_address"]).unique()
    classes = pl.read_parquet(CLASSES_FILE)
    class_map = dict(zip(classes["address"].to_list(), classes["class"].to_list()))

    print(f"Unique undirected/directed edges loaded: {edges.height:,}")
    print("Building undirected NetworkX graph for component & community analysis...")
    G = nx.Graph()
    G.add_nodes_from(classes["address"].to_list())
    G.add_edges_from(zip(edges["input_address"].to_list(), edges["output_address"].to_list()))
    print(f"Graph built: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} undirected edges ({time.time() - t0:.1f}s)")

    # 1. Connected Components
    t1 = time.time()
    components = sorted(nx.connected_components(G), key=len, reverse=True)
    print(f"Connected components found: {len(components):,} (largest={len(components[0]):,}) in {time.time() - t1:.1f}s")

    wallet_comp_id = {}
    wallet_comp_size = {}
    large_nodes = []
    small_components = []

    for cid, comp in enumerate(components):
        csize = len(comp)
        for w in comp:
            wallet_comp_id[w] = cid
            wallet_comp_size[w] = csize
        if csize >= 3:
            large_nodes.extend(comp)
        else:
            small_components.append(comp)

    # 2. Louvain Community Detection on components with size >= 3
    t2 = time.time()
    print(f"Running Louvain community detection on {len(large_nodes):,} nodes in components of size >= 3...")
    sub_G = G.subgraph(large_nodes)
    louvain_comms = list(nx.community.louvain_communities(sub_G, resolution=1.0, seed=42))
    print(f"Louvain communities detected (from size>=3 components): {len(louvain_comms):,} in {time.time() - t2:.1f}s")

    # Combine Louvain communities + trivial size 1-2 components, sorted by size descending
    all_communities = sorted(louvain_comms + small_components, key=len, reverse=True)

    wallet_rows = []
    summary_rows = []

    for comm_id, members in enumerate(all_communities):
        csize = len(members)
        illicit = 0
        licit = 0
        unknown = 0

        for w in members:
            cls = class_map.get(w, 3)
            if cls == 1:
                illicit += 1
            elif cls == 2:
                licit += 1
            else:
                unknown += 1
            wallet_rows.append((w, wallet_comp_id[w], wallet_comp_size[w], comm_id, csize))

        labeled = illicit + licit
        conc = illicit / csize if csize > 0 else 0.0
        labeled_rate = illicit / labeled if labeled > 0 else 0.0
        tier, summary_text = classify_community(csize, illicit, licit)

        summary_rows.append({
            "community_id": comm_id,
            "size": csize,
            "illicit_count": illicit,
            "licit_count": licit,
            "unknown_count": unknown,
            "illicit_concentration": round(conc, 6),
            "labeled_illicit_rate": round(labeled_rate, 6),
            "risk_tier": tier,
            "summary_text": summary_text,
        })

    wallet_df = pl.DataFrame(
        wallet_rows,
        schema=["address", "component_id", "component_size", "community_id", "community_size"],
        orient="row",
    )
    summary_df = pl.DataFrame(summary_rows)

    wallet_df.write_parquet(WALLET_COMM_OUT, compression="zstd")
    summary_df.write_parquet(COMM_SUMMARY_OUT, compression="zstd")

    print("\n========== GRAPH INTELLIGENCE SUMMARY ==========")
    print(f"Total wallets mapped: {wallet_df.height:,}")
    print(f"Total communities: {summary_df.height:,}")
    print("Community risk tiers:")
    print(summary_df.group_by("risk_tier").agg([
        pl.len().alias("communities"),
        pl.col("size").sum().alias("total_wallets"),
        pl.col("illicit_count").sum().alias("illicit_wallets"),
    ]).sort("risk_tier"))

    print("\nTop 10 suspicious communities (HIGH/MEDIUM by illicit_count):")
    top10 = (
        summary_df.filter(pl.col("risk_tier").is_in(["HIGH", "MEDIUM"]))
        .sort(["illicit_count", "illicit_concentration"], descending=True)
        .head(10)
    )
    print(top10.select(["community_id", "size", "illicit_count", "licit_count", "unknown_count", "illicit_concentration", "risk_tier"]))

    print(f"\nSaved: {WALLET_COMM_OUT}")
    print(f"Saved: {COMM_SUMMARY_OUT}")
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
