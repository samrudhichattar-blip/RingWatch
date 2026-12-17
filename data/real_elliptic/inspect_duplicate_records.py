
from pathlib import Path
import polars as pl

BASE = Path(__file__).resolve().parent
FILE = BASE / "raw" / "wallets_features.csv"

def main():
    df = pl.scan_csv(FILE)

    print("Checking feature columns...")
    schema = df.collect_schema()
    print("Total columns:", len(schema))
    print("Columns:", schema.names())

    print("\nFinding repeated wallet-time groups...")

    repeated = (
        df.group_by(["address", "Time step"])
        .agg(pl.len().alias("row_count"))
        .filter(pl.col("row_count") > 1)
        .sort("row_count", descending=True)
        .collect()
    )

    print("Repeated wallet-time groups:", repeated.height)
    print("\nLargest repeated groups:")
    print(repeated.head(10))

    if repeated.height:
        sample = repeated.head(3).select(
            ["address", "Time step"]
        )

        examples = (
            df.join(
                sample.lazy(),
                on=["address", "Time step"],
                how="inner"
            )
            .collect()
        )

        print("\n========== SAMPLE RECORDS ==========")
        print(examples)

    print("\nInspection completed. No data modified.")

if __name__ == "__main__":
    main()
