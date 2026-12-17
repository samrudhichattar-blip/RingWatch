
from pathlib import Path
import polars as pl
import time

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw"
PROCESSED = BASE / "processed"

PROCESSED.mkdir(exist_ok=True)

def convert_file(filename):
    source = RAW / filename
    destination = PROCESSED / filename.replace(".csv", ".parquet")

    print(f"\nConverting {filename}...")
    start = time.time()

    df = pl.read_csv(source)

    df.write_parquet(
        destination,
        compression="zstd"
    )

    print(f"Rows: {df.height:,}")
    print(f"Saved: {destination}")
    print(f"Time: {time.time() - start:.2f} seconds")

def main():
    convert_file("wallets_classes.csv")
    convert_file("AddrAddr_edgelist.csv")

    print("\nAll conversions completed!")

if __name__ == "__main__":
    main()
