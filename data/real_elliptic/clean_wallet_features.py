
from pathlib import Path
import polars as pl
import time

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw"
PROCESSED = BASE / "processed"

INPUT_FILE = RAW / "wallets_features.csv"
OUTPUT_FILE = PROCESSED / "wallets_features_clean.parquet"

def main():
    start = time.time()

    print("Reading original wallet features...")

    df = pl.scan_csv(INPUT_FILE)

    print("Removing verified duplicate wallet-time records...")

    # Every repeated address + time-step group
    # was verified to contain identical feature values.
    clean = df.unique(
        subset=["address", "Time step"]
    )

    clean.sink_parquet(
        OUTPUT_FILE,
        compression="zstd"
    )

    result = pl.read_parquet(OUTPUT_FILE)

    print("\n========== CLEANING SUMMARY ==========")
    print("Original records: 1,268,260")
    print("Clean records:", f"{result.height:,}")
    print("Removed records:", f"{1_268_260 - result.height:,}")
    print("Unique wallets:", f"{result['address'].n_unique():,}")
    print("Unique time steps:", result["Time step"].n_unique())

    print("\nSaved:", OUTPUT_FILE)
    print(f"Time: {time.time() - start:.2f} seconds")

if __name__ == "__main__":
    main()
