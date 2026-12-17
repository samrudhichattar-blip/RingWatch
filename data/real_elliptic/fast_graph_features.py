
from pathlib import Path
import polars as pl
import time

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"

EDGE_FILE = PROCESSED / "AddrAddr_edgelist.parquet"
OUTPUT_FILE = PROCESSED / "full_graph_features.parquet"

def main():
    start = time.time()

    print("Loading complete edge dataset...")

    edges = pl.scan_parquet(EDGE_FILE)

    # Calculate outgoing connections per wallet
    print("Calculating outgoing connections...")

    outgoing = (
        edges
        .group_by("input_address")
        .agg(pl.len().alias("out_degree"))
        .rename({"input_address": "address"})
    )

    # Calculate incoming connections per wallet
    print("Calculating incoming connections...")

    incoming = (
        edges
        .group_by("output_address")
        .agg(pl.len().alias("in_degree"))
        .rename({"output_address": "address"})
    )

    # Combine incoming and outgoing counts
    print("Combining graph features...")

    features = (
        outgoing
        .join(incoming, on="address", how="full", coalesce=True)
        .with_columns([
            pl.col("in_degree").fill_null(0),
            pl.col("out_degree").fill_null(0)
        ])
        .with_columns(
            (
                pl.col("in_degree") + pl.col("out_degree")
            ).alias("total_degree")
        )
        .sort("total_degree", descending=True)
    )

    print("Saving graph features...")

    features.sink_parquet(
        OUTPUT_FILE,
        compression="zstd"
    )

    print("\n========== GRAPH FEATURE SUMMARY ==========")

    result = pl.read_parquet(OUTPUT_FILE)

    print("Wallets analyzed:", f"{result.height:,}")
    print("Total incoming connections:", f"{result['in_degree'].sum():,}")
    print("Total outgoing connections:", f"{result['out_degree'].sum():,}")

    print("\nTop 10 connected wallets:")
    print(result.head(10))

    print("\nSaved:", OUTPUT_FILE)
    print(f"Total time: {time.time() - start:.2f} seconds")


if __name__ == "__main__":
    main()
