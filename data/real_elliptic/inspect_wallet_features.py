
from pathlib import Path
import polars as pl

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw"

FILE = RAW / "wallets_features.csv"

def main():
    print("Inspecting Elliptic++ wallet features...")

    # Check file size
    size_mb = FILE.stat().st_size / (1024 * 1024)
    print(f"\nFile size: {size_mb:.2f} MB")

    # Read schema without loading the entire dataset
    data = pl.scan_csv(
        FILE,
        infer_schema_length=1000
    )

    schema = data.collect_schema()

    print("\n========== COLUMN INFORMATION ==========")
    print("Total columns:", len(schema))

    for column, dtype in schema.items():
        print(f"{column}: {dtype}")

    print("\n========== FIRST 5 ROWS ==========")
    print(data.head(5).collect())

    print("\n========== ROW COUNT ==========")
    print(f"Total rows: {data.select(pl.len()).collect().item():,}")

    print("\nInspection completed.")

if __name__ == "__main__":
    main()
