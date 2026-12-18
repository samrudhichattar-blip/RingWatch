"""
Phase 1: Leakage-Safe Temporal Validation for Elliptic++ Actors Dataset.

Compares the existing wallet-disjoint baseline against a chronological split
(train on earlier time steps <= T_CUT, test on newly appearing wallets > T_CUT),
auditing two leakage sources:
  1. Temporal / lifetime shortcut features (Time step, block heights, lifetime).
  2. Full-network static graph degrees (computed across all 49 time steps).

Outputs:
  - data/real_elliptic/processed/temporal_distribution.csv
  - data/real_elliptic/processed/temporal_validation_results.csv

Run from project root:
  python data/real_elliptic/temporal_validation.py
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import polars as pl
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"

ML_DATASET = PROCESSED / "ringwatch_ml_dataset.parquet"
EDGELIST = PROCESSED / "AddrAddr_edgelist.parquet"
DIST_OUT = PROCESSED / "temporal_distribution.csv"
RESULTS_OUT = PROCESSED / "temporal_validation_results.csv"

T_CUT = 34  # Standard Elliptic chronological split (~70% train: steps 1..34, test: 35..49)

TEMPORAL_LEAK_FEATURES = [
    "Time step",
    "first_block_appeared_in",
    "last_block_appeared_in",
    "first_sent_block",
    "first_received_block",
    "lifetime_in_blocks",
    "num_timesteps_appeared_in",
]

GRAPH_FEATURES = ["in_degree", "out_degree", "total_degree"]


def compute_subgraph_degrees(edges: pl.DataFrame, allowed_wallets: set[str] | None) -> pl.DataFrame:
    """Compute directed in/out/total degree on edges restricted to allowed_wallets (or all edges if None)."""
    if allowed_wallets is not None:
        sub = edges.filter(
            pl.col("input_address").is_in(allowed_wallets)
            & pl.col("output_address").is_in(allowed_wallets)
        )
    else:
        sub = edges

    out_deg = sub.group_by("input_address").len().rename({"input_address": "address", "len": "sub_out_degree"})
    in_deg = sub.group_by("output_address").len().rename({"output_address": "address", "len": "sub_in_degree"})

    deg = (
        out_deg.join(in_deg, on="address", how="full", coalesce=True)
        .with_columns([
            pl.col("sub_out_degree").fill_null(0).cast(pl.Int64),
            pl.col("sub_in_degree").fill_null(0).cast(pl.Int64),
        ])
        .with_columns((pl.col("sub_in_degree") + pl.col("sub_out_degree")).alias("sub_total_degree"))
    )
    return deg


def evaluate_experiment(
    name: str,
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    feature_cols: list[str],
) -> dict:
    """Train RandomForest with equal per-wallet weight and evaluate at wallet level."""
    X_train = train_df.select(feature_cols).to_numpy()
    X_test = test_df.select(feature_cols).to_numpy()

    y_train = (train_df["class"].to_numpy() == 1).astype(int)
    y_test = (test_df["class"].to_numpy() == 1).astype(int)

    counts = train_df.group_by("address").len()
    count_map = dict(zip(counts["address"].to_list(), counts["len"].to_list()))
    weights = np.array([1.0 / count_map[a] for a in train_df["address"].to_list()])

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    t0 = time.time()
    model.fit(X_train, y_train, sample_weight=weights)
    probs = model.predict_proba(X_test)[:, 1]
    elapsed = time.time() - t0

    wallet_eval = (
        pl.DataFrame({"address": test_df["address"], "actual": y_test, "probability": probs})
        .group_by("address")
        .agg([pl.col("actual").first(), pl.col("probability").mean().alias("probability")])
    )

    actual = wallet_eval["actual"].to_numpy()
    scores = wallet_eval["probability"].to_numpy()
    pred = (scores >= 0.5).astype(int)

    cm = confusion_matrix(actual, pred)
    tn, fp, fn, tp = (cm.ravel() if cm.size == 4 else (0, 0, 0, 0))

    res = {
        "experiment": name,
        "features": len(feature_cols),
        "train_wallets": train_df["address"].n_unique(),
        "test_wallets": len(actual),
        "precision": float(precision_score(actual, pred, zero_division=0)),
        "recall": float(recall_score(actual, pred, zero_division=0)),
        "f1": float(f1_score(actual, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(actual, scores)),
        "roc_auc": float(roc_auc_score(actual, scores)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "seconds": round(elapsed, 2),
    }
    print(
        f"[{name}] feats={res['features']} | P={res['precision']:.4f} R={res['recall']:.4f} "
        f"F1={res['f1']:.4f} PR-AUC={res['pr_auc']:.4f} ROC-AUC={res['roc_auc']:.4f} ({elapsed:.1f}s)"
    )
    return res


def main():
    t_start = time.time()
    print("Loading ringwatch_ml_dataset.parquet...")
    df_all = pl.read_parquet(ML_DATASET)

    # 1. Compute wallet first/last appearance across ALL wallets (including unknown) for causal cutoff
    wallet_span = df_all.group_by("address").agg([
        pl.col("Time step").min().alias("first_ts"),
        pl.col("Time step").max().alias("last_ts"),
    ])

    # Save per-timestep labeled distribution for analytics
    labeled = df_all.filter(pl.col("class").is_in([1, 2])).join(wallet_span, on="address", how="left")
    dist = (
        labeled.group_by("Time step")
        .agg([
            pl.len().alias("total_records"),
            (pl.col("class") == 1).sum().alias("illicit_records"),
            (pl.col("class") == 2).sum().alias("licit_records"),
            pl.col("address").filter(pl.col("class") == 1).n_unique().alias("illicit_wallets"),
            pl.col("address").filter(pl.col("class") == 2).n_unique().alias("licit_wallets"),
        ])
        .sort("Time step")
    )
    dist.write_csv(DIST_OUT)
    print(f"Saved temporal distribution -> {DIST_OUT}")

    # 2. Build chronological wallet-disjoint split at T_CUT
    # Train: observations at Time step <= T_CUT (wallets active in <= T_CUT)
    # Test: observations at Time step > T_CUT for NEWLY appearing wallets (first_ts > T_CUT)
    train_df = labeled.filter(pl.col("Time step") <= T_CUT)
    test_df = labeled.filter((pl.col("Time step") > T_CUT) & (pl.col("first_ts") > T_CUT))

    spanning_wallets = labeled.filter((pl.col("first_ts") <= T_CUT) & (pl.col("last_ts") > T_CUT))["address"].n_unique()

    print("\n========== TEMPORAL SPLIT SUMMARY (T_CUT = %d) ==========" % T_CUT)
    print(f"Train (t <= {T_CUT}): {train_df.height:,} rows | {train_df['address'].n_unique():,} wallets "
          f"(Illicit={train_df.filter(pl.col('class')==1)['address'].n_unique():,}, "
          f"Licit={train_df.filter(pl.col('class')==2)['address'].n_unique():,})")
    print(f"Test  (t >  {T_CUT}, new wallets): {test_df.height:,} rows | {test_df['address'].n_unique():,} wallets "
          f"(Illicit={test_df.filter(pl.col('class')==1)['address'].n_unique():,}, "
          f"Licit={test_df.filter(pl.col('class')==2)['address'].n_unique():,})")
    print(f"Labeled wallets spanning across T_CUT (excluded from test to keep wallet-disjoint): {spanning_wallets:,}")

    # 3. Compute causal train-window subgraph degrees (only edges between wallets observed by T_CUT)
    print("\nComputing train-window causal subgraph degrees...")
    edges = pl.read_parquet(EDGELIST)
    train_period_wallets = set(
        df_all.filter(pl.col("Time step") <= T_CUT)["address"].unique().to_list()
    )
    train_sub_deg = compute_subgraph_degrees(edges, train_period_wallets)

    train_sub = (
        train_df.join(train_sub_deg, on="address", how="left")
        .with_columns([
            pl.col("sub_in_degree").fill_null(0),
            pl.col("sub_out_degree").fill_null(0),
            pl.col("sub_total_degree").fill_null(0),
        ])
    )
    # At test time (t > T_CUT), all edges up to the test horizon are observable
    test_sub = test_df.with_columns([
        pl.col("in_degree").alias("sub_in_degree"),
        pl.col("out_degree").alias("sub_out_degree"),
        pl.col("total_degree").alias("sub_total_degree"),
    ])

    excluded_meta = {"address", "class", "first_ts", "last_ts"}
    sub_graph_cols = ["sub_in_degree", "sub_out_degree", "sub_total_degree"]

    all_orig_features = [c for c in labeled.columns if c not in excluded_meta]
    leak_safe_trad = [
        c for c in all_orig_features
        if c not in TEMPORAL_LEAK_FEATURES and c not in GRAPH_FEATURES
    ]
    leak_safe_combined_full_deg = leak_safe_trad + GRAPH_FEATURES
    leak_safe_combined_sub_deg = leak_safe_trad + sub_graph_cols

    print("\n========== RUNNING TEMPORAL VALIDATION EXPERIMENTS ==========")
    results = [
        evaluate_experiment("Temporal - All Features (Leaky)", train_df, test_df, all_orig_features),
        evaluate_experiment("Temporal - Traditional (Leakage-Safe)", train_df, test_df, leak_safe_trad),
        evaluate_experiment("Temporal - Combined (Full-Graph Deg)", train_df, test_df, leak_safe_combined_full_deg),
        evaluate_experiment("Temporal - Combined (Subgraph Deg, Safe)", train_sub, test_sub, leak_safe_combined_sub_deg),
    ]

    res_df = pd.DataFrame(results)
    res_df.to_csv(RESULTS_OUT, index=False)

    print("\n========== TEMPORAL VALIDATION SUMMARY ==========")
    cols_show = ["experiment", "features", "precision", "recall", "f1", "pr_auc", "roc_auc"]
    print(res_df[cols_show].round(4).to_string(index=False))
    print(f"\nSaved: {RESULTS_OUT}")
    print(f"Total time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
