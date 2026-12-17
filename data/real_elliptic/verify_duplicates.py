
from pathlib import Path
import polars as pl

BASE = Path(__file__).resolve().parent
FILE = BASE / "raw" / "wallets_features.csv"

def main():
    print("Verifying duplicate wallet-time records...")

    df = pl.scan_csv(FILE)

    # All columns except the wallet identifier
    schema = df.collect_schema()
    feature_columns = [
        col for col in schema.names()
        if col not in ["address", "Time step"]
    ]

    # Count rows and distinct feature records per wallet-time pair
    grouped = (
        df.group_by(["address", "Time step"])
        .agg([
            pl.len().alias("row_count"),
            pl.struct(feature_columns)
              .n_unique()
              .alias("distinct_feature_records")
        ])
    )

    summary = grouped.select([
        pl.len().alias("wallet_time_groups"),
        (pl.col("row_count") > 1)
            .sum().alias("repeated_groups"),
        (pl.col("distinct_feature_records") == 1)
            .sum().alias("groups_with_identical_features"),
        (pl.col("distinct_feature_records") > 1)
            .sum().alias("groups_with_conflicting_features"),
        pl.col("row_count").sum().alias("total_rows")
    ]).collect()

    print("\n========== DUPLICATE VERIFICATION ==========")
    print(summary)

    print("\n========== CONFLICTING EXAMPLES ==========")

    conflicts = (
        grouped
        .filter(pl.col("distinct_feature_records") > 1)
        .sort("distinct_feature_records", descending=True)
        .head(10)
        .collect()
    )

    print(conflicts)

    print("\nVerification completed. Original data unchanged.")

if __name__ == "__main__":
    main()
