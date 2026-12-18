"""
Phase 3 (Batch Precomputation): Build Wallet Risk Index across all 822,942 Elliptic++ wallets.

Scores all wallet-time records in ringwatch_ml_dataset.parquet using the trained
Random Forest model, aggregates to wallet-level mean ML score, joins community
illicit concentration from Phase 2, and outputs a fast searchable index:
  - data/real_elliptic/processed/wallet_risk_index.parquet

Run from project root (after build_graph_intelligence.py):
  python data/real_elliptic/build_wallet_risk_index.py
"""
from pathlib import Path
import time

import joblib
import numpy as np
import polars as pl

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"
MODELS = BASE / "models"

ML_DATASET = PROCESSED / "ringwatch_ml_dataset.parquet"
TRAIN_DATA = PROCESSED / "train_data.parquet"
WALLET_COMM = PROCESSED / "wallet_communities.parquet"
COMM_SUMMARY = PROCESSED / "community_summaries.parquet"
MODEL_PATH = MODELS / "elliptic_random_forest.joblib"
OUTPUT_PATH = PROCESSED / "wallet_risk_index.parquet"

BATCH_SIZE = 150_000


def main():
    t0 = time.time()
    print("Loading model and schema...")
    model = joblib.load(MODEL_PATH)
    schema = pl.read_parquet_schema(TRAIN_DATA)
    feature_cols = [c for c in schema.keys() if c not in {"address", "class"}]

    print("Loading ringwatch_ml_dataset.parquet...")
    df = pl.read_parquet(
        ML_DATASET,
        columns=["address", "class", "Time step", "in_degree", "out_degree", "total_degree"] +
        [c for c in feature_cols if c not in {"Time step", "in_degree", "out_degree", "total_degree"}],
    )

    n_rows = df.height
    print(f"Scoring {n_rows:,} wallet-time observations in batches of {BATCH_SIZE:,}...")
    probs = np.empty(n_rows, dtype=np.float32)

    for start in range(0, n_rows, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_rows)
        X_batch = df.slice(start, end - start).select(feature_cols).to_numpy()
        probs[start:end] = model.predict_proba(X_batch)[:, 1].astype(np.float32)
        print(f"  scored {end:,} / {n_rows:,} ({time.time() - t0:.1f}s)")

    scored = pl.DataFrame({
        "address": df["address"],
        "class": df["class"],
        "Time step": df["Time step"],
        "in_degree": df["in_degree"],
        "out_degree": df["out_degree"],
        "total_degree": df["total_degree"],
        "obs_prob": probs,
    })

    print("Aggregating to wallet level...")
    wallet_df = (
        scored.group_by("address")
        .agg([
            pl.col("class").first().alias("dataset_class"),
            pl.len().alias("observations"),
            pl.col("Time step").min().alias("first_timestep"),
            pl.col("Time step").max().alias("last_timestep"),
            pl.col("in_degree").first(),
            pl.col("out_degree").first(),
            pl.col("total_degree").first(),
            pl.col("obs_prob").mean().alias("ml_score"),
        ])
    )

    if WALLET_COMM.exists() and COMM_SUMMARY.exists():
        print("Joining community intelligence...")
        wc = pl.read_parquet(WALLET_COMM)
        cs = pl.read_parquet(COMM_SUMMARY).select([
            "community_id",
            "illicit_concentration",
            "risk_tier",
        ]).rename({"risk_tier": "community_risk_tier"})
        wallet_df = wallet_df.join(wc, on="address", how="left").join(cs, on="community_id", how="left")
    else:
        wallet_df = wallet_df.with_columns([
            pl.lit(None).cast(pl.Int64).alias("component_id"),
            pl.lit(1).cast(pl.Int64).alias("component_size"),
            pl.lit(None).cast(pl.Int64).alias("community_id"),
            pl.lit(1).cast(pl.Int64).alias("community_size"),
            pl.lit(0.0).alias("illicit_concentration"),
            pl.lit("LOW").alias("community_risk_tier"),
        ])

    wallet_df = wallet_df.with_columns([
        pl.col("illicit_concentration").fill_null(0.0),
        pl.col("community_risk_tier").fill_null("LOW"),
    ])

    # Composite risk score = 0.80 * ml_score + 0.20 * min(1.0, illicit_concentration * 2.5)
    # (1-hop neighbor ratio is computed live on individual wallet investigation)
    wallet_df = wallet_df.with_columns([
        (
            0.80 * pl.col("ml_score")
            + 0.20 * (pl.col("illicit_concentration") * 2.5).clip(0.0, 1.0)
        ).clip(0.0, 1.0).round(4).alias("risk_score"),
    ]).with_columns([
        pl.when(pl.col("risk_score") >= 0.70).then(pl.lit("HIGH"))
        .when(pl.col("risk_score") >= 0.40).then(pl.lit("MEDIUM"))
        .otherwise(pl.lit("LOW"))
        .alias("risk_category"),
        pl.col("ml_score").round(4),
    ])

    wallet_df.write_parquet(OUTPUT_PATH, compression="zstd")

    print("\n========== WALLET RISK INDEX SUMMARY ==========")
    print(f"Total wallets indexed: {wallet_df.height:,}")
    print(wallet_df.group_by("risk_category").agg([
        pl.len().alias("wallets"),
        (pl.col("dataset_class") == 1).sum().alias("known_illicit"),
        (pl.col("dataset_class") == 2).sum().alias("known_licit"),
        (pl.col("dataset_class") == 3).sum().alias("unknown_label"),
    ]).sort("risk_category"))
    print(f"\nSaved: {OUTPUT_PATH} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
