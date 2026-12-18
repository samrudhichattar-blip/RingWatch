"""
Phase 3: Wallet Risk Scoring & Tree-Path Explainability Engine (Elliptic++).

Combines:
  1. Uncalibrated Random Forest score (averaged across wallet time-step records).
  2. Community & 1-hop neighbor illicit concentration evidence.
  3. Exact tree-path feature contributions (Saabas / TreeExplainer-style attribution
     across all estimators in the Random Forest) so every prediction has transparent
     positive/negative feature drivers without requiring C++ build dependencies.

Note: Model scores are uncalibrated Random Forest class-vote averages, NOT
calibrated real-world fraud probabilities.
"""
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
ELLIPTIC_DIR = ROOT / "data" / "real_elliptic"
PROCESSED = ELLIPTIC_DIR / "processed"
MODELS = ELLIPTIC_DIR / "models"

ML_DATASET_PATH = PROCESSED / "ringwatch_ml_dataset.parquet"
TRAIN_DATA_PATH = PROCESSED / "train_data.parquet"
EDGELIST_PATH = PROCESSED / "AddrAddr_edgelist.parquet"
WALLET_COMM_PATH = PROCESSED / "wallet_communities.parquet"
COMM_SUMMARY_PATH = PROCESSED / "community_summaries.parquet"
WALLET_INDEX_PATH = PROCESSED / "wallet_risk_index.parquet"
MODEL_PATH = MODELS / "elliptic_random_forest.joblib"

EXCLUDED_COLS = {"address", "class"}

FEATURE_LABELS = {
    "first_sent_block": "First sent block",
    "out_degree": "Outgoing wallet connections (out-degree)",
    "in_degree": "Incoming wallet connections (in-degree)",
    "total_degree": "Total wallet connections (degree)",
    "fees_min": "Minimum transaction fee",
    "fees_median": "Median transaction fee",
    "fees_mean": "Mean transaction fee",
    "fees_max": "Maximum transaction fee",
    "fees_total": "Total fees paid",
    "total_txs": "Total transactions",
    "blocks_btwn_txs_mean": "Mean blocks between transactions",
    "blocks_btwn_txs_total": "Total blocks between transactions",
    "lifetime_in_blocks": "Wallet lifetime (blocks)",
    "first_block_appeared_in": "First block appeared in",
    "last_block_appeared_in": "Last block appeared in",
    "btc_sent_max": "Max BTC sent",
    "btc_sent_total": "Total BTC sent",
    "btc_received_total": "Total BTC received",
    "num_txs_as_sender": "Transactions as sender",
    "num_txs_as receiver": "Transactions as receiver",
    "transacted_w_address_total": "Unique counterparty addresses",
    "Time step": "Observation time step",
}


def risk_category(score: float) -> str:
    if score >= 0.70:
        return "HIGH"
    if score >= 0.40:
        return "MEDIUM"
    return "LOW"


def class_label_name(cls_val: int | None) -> str:
    return {1: "Illicit", 2: "Licit", 3: "Unknown"}.get(cls_val, "Unknown")


@lru_cache(maxsize=1)
def load_model_and_features() -> tuple[Any, list[str]]:
    model = joblib.load(MODEL_PATH)
    schema = pl.read_parquet_schema(TRAIN_DATA_PATH)
    feature_cols = [c for c in schema.keys() if c not in EXCLUDED_COLS]
    return model, feature_cols


def compute_tree_path_contributions(model: Any, x_row: np.ndarray, feature_cols: list[str], top_k: int = 8) -> list[dict]:
    """
    Compute exact tree-path feature contributions (Saabas method) across all trees
    in a scikit-learn RandomForestClassifier for a single feature vector x_row.
    """
    n_features = len(feature_cols)
    total_contrib = np.zeros(n_features, dtype=np.float64)
    n_trees = len(model.estimators_)

    for estimator in model.estimators_:
        tree = estimator.tree_
        node = 0
        # Class 1 (illicit) probability at root
        root_vals = tree.value[0][0]
        prev_prob = float(root_vals[1] / root_vals.sum()) if root_vals.sum() > 0 else 0.5

        while tree.children_left[node] != tree.children_right[node]:
            feat_idx = int(tree.feature[node])
            thresh = float(tree.threshold[node])
            next_node = int(tree.children_left[node] if x_row[feat_idx] <= thresh else tree.children_right[node])
            next_vals = tree.value[next_node][0]
            next_prob = float(next_vals[1] / next_vals.sum()) if next_vals.sum() > 0 else prev_prob
            total_contrib[feat_idx] += (next_prob - prev_prob)
            prev_prob = next_prob
            node = next_node

    mean_contrib = total_contrib / max(n_trees, 1)
    ranked_idx = np.argsort(np.abs(mean_contrib))[::-1][:top_k]

    results = []
    for idx in ranked_idx:
        feat = feature_cols[int(idx)]
        val = float(x_row[int(idx)])
        contrib = float(mean_contrib[int(idx)])
        results.append({
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat.replace("_", " ")),
            "value": round(val, 4),
            "contribution": round(contrib, 5),
            "direction": "increases_risk" if contrib >= 0 else "reduces_risk",
        })
    return results


def compute_composite_risk(
    ml_score: float,
    comm_illicit_conc: float,
    illicit_neighbor_count: int,
    total_neighbor_count: int,
) -> tuple[float, str, dict]:
    """
    Transparent, deterministic risk score combining ML score + graph/community evidence.
    """
    neighbor_illicit_ratio = (
        illicit_neighbor_count / total_neighbor_count if total_neighbor_count > 0 else 0.0
    )
    ml_part = 0.75 * ml_score
    comm_part = 0.15 * min(1.0, comm_illicit_conc * 2.5)
    neighbor_part = 0.10 * min(1.0, neighbor_illicit_ratio * 2.0)

    composite = float(np.clip(ml_part + comm_part + neighbor_part, 0.0, 1.0))
    tier = risk_category(composite)
    breakdown = {
        "ml_component": round(ml_part, 4),
        "community_component": round(comm_part, 4),
        "neighbor_component": round(neighbor_part, 4),
        "illicit_neighbor_ratio": round(neighbor_illicit_ratio, 4),
    }
    return round(composite, 4), tier, breakdown


def investigate_wallet(address: str, max_neighbors: int = 80) -> dict | None:
    """
    Full investigation payload for a single Elliptic++ wallet address:
      - ML prediction (uncalibrated model score)
      - Composite risk score & category (LOW / MEDIUM / HIGH)
      - Top contributing features (tree-path attributions)
      - Community & connected component membership
      - 1-hop connected wallets & edges
      - Plain-language evidence bullets
    """
    obs_df = pl.scan_parquet(ML_DATASET_PATH).filter(pl.col("address") == address).collect()
    if obs_df.height == 0:
        return None

    model, feature_cols = load_model_and_features()
    X_obs = obs_df.select(feature_cols).to_numpy()
    obs_probs = model.predict_proba(X_obs)[:, 1]
    ml_score = float(np.mean(obs_probs))
    best_idx = int(np.argmax(obs_probs))

    cls_val = int(obs_df["class"][0]) if obs_df["class"][0] is not None else 3
    timesteps = sorted(obs_df["Time step"].to_list())
    in_deg = int(obs_df["in_degree"][0])
    out_deg = int(obs_df["out_degree"][0])
    total_deg = int(obs_df["total_degree"][0])

    # Top feature contributions on highest-risk observation
    top_features = compute_tree_path_contributions(model, X_obs[best_idx], feature_cols, top_k=10)

    # Community & component membership
    comm_info = None
    comm_conc = 0.0
    if WALLET_COMM_PATH.exists() and COMM_SUMMARY_PATH.exists():
        wc = pl.scan_parquet(WALLET_COMM_PATH).filter(pl.col("address") == address).collect()
        if wc.height > 0:
            row = wc.row(0, named=True)
            cs = pl.scan_parquet(COMM_SUMMARY_PATH).filter(pl.col("community_id") == row["community_id"]).collect()
            if cs.height > 0:
                crow = cs.row(0, named=True)
                comm_conc = float(crow["illicit_concentration"])
                comm_info = {
                    "component_id": int(row["component_id"]),
                    "component_size": int(row["component_size"]),
                    "community_id": int(row["community_id"]),
                    "community_size": int(crow["size"]),
                    "illicit_count": int(crow["illicit_count"]),
                    "licit_count": int(crow["licit_count"]),
                    "unknown_count": int(crow["unknown_count"]),
                    "illicit_concentration": round(comm_conc, 4),
                    "labeled_illicit_rate": round(float(crow["labeled_illicit_rate"]), 4),
                    "risk_tier": crow["risk_tier"],
                    "summary_text": crow["summary_text"],
                }

    # 1-hop ego network edges
    edges_df = (
        pl.scan_parquet(EDGELIST_PATH)
        .filter((pl.col("input_address") == address) | (pl.col("output_address") == address))
        .head(max_neighbors)
        .collect()
    )
    neighbor_addrs = set(edges_df["input_address"].to_list() + edges_df["output_address"].to_list())
    neighbor_addrs.discard(address)

    neighbor_classes = {}
    if neighbor_addrs:
        nc_df = (
            pl.scan_parquet(PROCESSED / "wallets_classes.parquet")
            .filter(pl.col("address").is_in(list(neighbor_addrs)))
            .collect()
        )
        neighbor_classes = dict(zip(nc_df["address"].to_list(), nc_df["class"].to_list()))

    illicit_neighbors = sum(1 for a in neighbor_addrs if neighbor_classes.get(a) == 1)
    licit_neighbors = sum(1 for a in neighbor_addrs if neighbor_classes.get(a) == 2)

    risk_score, tier, breakdown = compute_composite_risk(
        ml_score=ml_score,
        comm_illicit_conc=comm_conc,
        illicit_neighbor_count=illicit_neighbors,
        total_neighbor_count=len(neighbor_addrs),
    )

    # Human-readable evidence
    evidence = [
        f"Random Forest uncalibrated score: {ml_score:.3f} across {obs_df.height} time-step record(s) (steps {timesteps[0]}..{timesteps[-1]}).",
        f"Network degree: {total_deg} total links ({in_deg} incoming, {out_deg} outgoing).",
    ]
    if comm_info:
        evidence.append(
            f"Community #{comm_info['community_id']} ({comm_info['risk_tier']} tier): "
            f"{comm_info['illicit_count']} illicit / {comm_info['community_size']} total wallets "
            f"({comm_info['illicit_concentration'] * 100:.1f}% concentration)."
        )
    if illicit_neighbors > 0:
        evidence.append(
            f"Direct 1-hop exposure: connected to {illicit_neighbors} known illicit wallet(s) "
            f"(out of {len(neighbor_addrs)} sampled neighbors)."
        )
    for f in top_features[:3]:
        sign = "+" if f["contribution"] >= 0 else ""
        evidence.append(f"Feature driver: {f['label']} = {f['value']:,.2f} ({sign}{f['contribution']:.4f} impact).")

    neighbors_list = [
        {
            "address": a,
            "class": int(neighbor_classes.get(a, 3)),
            "class_label": class_label_name(neighbor_classes.get(a, 3)),
        }
        for a in sorted(neighbor_addrs)
    ]
    edges_list = [
        {"source": r["input_address"], "target": r["output_address"]}
        for r in edges_df.iter_rows(named=True)
    ]

    return {
        "address": address,
        "dataset_class": cls_val,
        "dataset_label": class_label_name(cls_val),
        "observations": obs_df.height,
        "timesteps": timesteps,
        "ml_score": round(ml_score, 4),
        "ml_score_note": "Uncalibrated Random Forest class-vote score (not a calibrated real-world probability).",
        "risk_score": risk_score,
        "risk_category": tier,
        "score_breakdown": breakdown,
        "degree": {"in_degree": in_deg, "out_degree": out_deg, "total_degree": total_deg},
        "community": comm_info,
        "neighbor_summary": {
            "sampled_neighbors": len(neighbor_addrs),
            "illicit_neighbors": illicit_neighbors,
            "licit_neighbors": licit_neighbors,
            "unknown_neighbors": len(neighbor_addrs) - illicit_neighbors - licit_neighbors,
        },
        "top_features": top_features,
        "evidence": evidence,
        "neighbors": neighbors_list,
        "edges": edges_list,
    }
