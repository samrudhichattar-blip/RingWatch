
from pathlib import Path
import polars as pl

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"

GRAPH_FILE = PROCESSED / "full_graph_features.parquet"
LABEL_FILE = PROCESSED / "wallets_classes.parquet"

OUTPUT_FILE = PROCESSED / "full_labeled_graph.parquet"

def main():
    print("Loading graph features and labels...")

    graph = pl.scan_parquet(GRAPH_FILE)
    labels = pl.scan_parquet(LABEL_FILE)

    print("Joining wallet data...")

    merged = graph.join(
        labels,
        left_on="address",
        right_on="address",
        how="full",
        coalesce=True
    )

    merged.sink_parquet(
        OUTPUT_FILE,
        compression="zstd"
    )

    result = pl.read_parquet(OUTPUT_FILE)

    print("\n========== FULL LABEL MATCHING ==========")
    print("Total records:", f"{result.height:,}")
    print("Missing labels:", result["class"].null_count())

    print("\nWallets by class:")
    print(
        result.group_by("class")
        .len()
        .sort("class")
    )

    print("\nSaved:", OUTPUT_FILE)

if __name__ == "__main__":
    main()
