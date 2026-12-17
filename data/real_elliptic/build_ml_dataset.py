
from pathlib import Path
import polars as pl
import time

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"

FEATURE_FILE = PROCESSED / "wallets_features_clean.parquet"
GRAPH_FILE = PROCESSED / "full_graph_features.parquet"
LABEL_FILE = PROCESSED / "wallets_classes.parquet"

OUTPUT_FILE = PROCESSED / "ringwatch_ml_dataset.parquet"


def main():
    start = time.time()

    print("Loading datasets...")

    features = pl.scan_parquet(FEATURE_FILE)
    graph = pl.scan_parquet(GRAPH_FILE)
    labels = pl.scan_parquet(LABEL_FILE)

    print("Joining original wallet features with graph features...")

    combined = features.join(
        graph,
        on="address",
        how="left"
    )

    print("Adding ground-truth labels...")

    combined = combined.join(
        labels,
        on="address",
        how="left"
    )

    print("Saving combined dataset...")

    combined.sink_parquet(
        OUTPUT_FILE,
        compression="zstd"
    )

    # Validate saved output
    result = pl.read_parquet(OUTPUT_FILE)

    print("\n========== RINGWATCH ML DATASET ==========")
    print("Total records:", f"{result.height:,}")
    print("Unique wallets:", f"{result['address'].n_unique():,}")
    print("Total columns:", len(result.columns))

    print("\nMissing labels:", result["class"].null_count())
    print("Missing graph features:", result["total_degree"].null_count())

    print("\nWallet classes:")
    print(
        result.group_by("class")
        .len()
        .sort("class")
    )

    print("\nSaved:", OUTPUT_FILE)
    print(f"Total time: {time.time() - start:.2f} seconds")


if __name__ == "__main__":
    main()
