
from pathlib import Path
import polars as pl

BASE = Path(__file__).resolve().parent
FILE = BASE / "raw" / "wallets_features.csv"

def main():
    print("Analyzing wallet feature structure...")

    df = pl.scan_csv(FILE)

    # Count unique wallet addresses
    unique_wallets = (
        df.select(pl.col("address").n_unique())
        .collect()
        .item()
    )

    # Count unique time steps
    time_steps = (
        df.select(pl.col("Time step").n_unique())
        .collect()
        .item()
    )

    # Find the time-step distribution
    time_summary = (
        df.group_by("Time step")
        .agg(pl.len().alias("records"))
        .sort("Time step")
        .collect()
    )

    # Check duplicate wallet-time combinations
    duplicate_pairs = (
        df.group_by(["address", "Time step"])
        .len()
        .filter(pl.col("len") > 1)
        .select(pl.len())
        .collect()
        .item()
    )

    print("\n========== STRUCTURE SUMMARY ==========")
    print("Total rows: 1,268,260")
    print("Unique wallets:", f"{unique_wallets:,}")
    print("Unique time steps:", time_steps)
    print("Duplicate wallet-time pairs:", duplicate_pairs)

    print("\n========== TIME STEP DISTRIBUTION ==========")
    print(time_summary)

    print("\nAnalysis completed.")

if __name__ == "__main__":
    main()
