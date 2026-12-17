
from pathlib import Path
import polars as pl

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"

FILES = {
    "Training": PROCESSED / "train_data.parquet",
    "Testing": PROCESSED / "test_data.parquet"
}

def inspect(name, path):
    print(f"\n========== {name.upper()} DATA ==========")

    df = pl.read_parquet(path)

    feature_columns = [
        c for c in df.columns
        if c not in ["address", "class"]
    ]

    print("Rows:", f"{df.height:,}")
    print("Candidate features:", len(feature_columns))

    # Missing values
    null_counts = df.select([
        pl.col(c).null_count().alias(c)
        for c in feature_columns
    ]).row(0, named=True)

    missing = {
        k: v for k, v in null_counts.items() if v > 0
    }

    print("Columns with missing values:", missing)

    # Non-finite numeric values
    numeric_columns = [
        c for c, dtype in df.schema.items()
        if c in feature_columns
        and dtype.is_numeric()
        and dtype.is_float()
    ]

    non_finite = {}

    if numeric_columns:
        checks = df.select([
            (~pl.col(c).is_finite())
            .sum()
            .alias(c)
            for c in numeric_columns
        ]).row(0, named=True)

        non_finite = {
            k: v for k, v in checks.items() if v > 0
        }

    print("Columns with NaN/Infinity:", non_finite)
    print("Candidate feature data types:")
    print(df.select(feature_columns).schema)

def main():
    for name, path in FILES.items():
        inspect(name, path)

    print("\nValidation completed. No files modified.")

if __name__ == "__main__":
    main()
