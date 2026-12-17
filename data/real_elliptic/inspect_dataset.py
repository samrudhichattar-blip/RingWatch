"""Safely inspect the Elliptic++ Actors CSVs before building a real-data pipeline.

Run from the RingWatch project root:
    python data/real_elliptic/inspect_dataset.py

The script reads only a few rows for previews and does not modify raw files.
"""
from pathlib import Path
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
CANDIDATE_DIRS = [HERE / "raw" / "Actors Dataset", HERE / "raw"]
REQUIRED = ["wallets_features.csv", "wallets_classes.csv", "AddrAddr_edgelist.csv"]


def find_data_dir() -> Path | None:
    for folder in CANDIDATE_DIRS:
        if all((folder / name).is_file() for name in REQUIRED):
            return folder
    return None


def load_csv(path: Path) -> pd.DataFrame:
    # Read CSV headers as provided by the dataset; don't silently assume an ID column.
    try:
        return pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def describe_file(path: Path) -> pd.DataFrame:
    print("\n" + "=" * 78)
    print(f"FILE: {path.name}")
    df = load_csv(path)
    print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]:,} columns")
    print("Columns:")
    for col in df.columns:
        print(f"  - {col!r} (dtype={df[col].dtype})")
    print("First 5 rows:")
    print(df.head().to_string(index=False, max_cols=12))
    if df.shape[1] > 12:
        print("(Preview limited to 12 columns; all column names are listed above.)")
    return df


def main() -> int:
    folder = find_data_dir()
    if folder is None:
        print("Elliptic++ Actors CSV files were not found.\n")
        print("Expected these three files together in one of these folders:")
        for candidate in CANDIDATE_DIRS:
            print(f"  {candidate}")
        print("\nRequired files:")
        for name in REQUIRED:
            print(f"  - {name}")
        print("\nDownload the Actors Dataset from the official link in this folder's README.")
        return 1

    print(f"Using data folder: {folder}")
    frames = {name: describe_file(folder / name) for name in REQUIRED}

    classes = frames["wallets_classes.csv"]
    print("\n" + "=" * 78)
    print("LABEL / CLASS COUNTS (candidate columns)")
    candidates = [c for c in classes.columns if any(k in str(c).lower() for k in ("class", "label", "target", "illicit", "licit"))]
    if not candidates:
        print("No obviously named class/label column found. Review the printed column names and preview.")
    else:
        for col in candidates:
            print(f"\nColumn: {col!r}")
            print(classes[col].value_counts(dropna=False).head(20).to_string())

    edges = frames["AddrAddr_edgelist.csv"]
    print("\n" + "=" * 78)
    print("EDGE FILE QUICK CHECK")
    print(f"Rows (candidate address-address links): {len(edges):,}")
    print("We have not yet inferred source/target columns. Use the exact headers above before graph construction.")

    print("\nInspection complete. No raw data was changed and no model was trained.")
    print("Next: use these real column names to write a documented loader and leakage-safe baseline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
 