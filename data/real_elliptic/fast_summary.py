
from pathlib import Path
import polars as pl

BASE = Path(__file__).resolve().parent / "raw"

CLASS_FILE = BASE / "wallets_classes.csv"
EDGE_FILE = BASE / "AddrAddr_edgelist.csv"

def main():
    print("Reading wallet labels...")

    labels = pl.scan_csv(CLASS_FILE)

    label_summary = (
        labels
        .group_by("class")
        .len()
        .collect()
        .sort("class")
    )

    print("\nWALLET LABELS")
    print(label_summary)

    print("\nReading edge statistics...")

    edges = pl.scan_csv(EDGE_FILE)

    edge_summary = edges.select([
        pl.len().alias("total_edges"),
        (
            pl.col("input_address")
            == pl.col("output_address")
        ).sum().alias("self_loops"),
        pl.col("input_address").is_null().sum().alias("missing_inputs"),
        pl.col("output_address").is_null().sum().alias("missing_outputs")
    ]).collect()

    print("\nEDGE SUMMARY")
    print(edge_summary)

    print("\nFast dataset summary completed.")

if __name__ == "__main__":
    main()

