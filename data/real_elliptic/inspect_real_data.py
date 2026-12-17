
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent / "raw"

FILES = {
    "Wallet Classes": BASE / "wallets_classes.csv",
    "Wallet Connections": BASE / "AddrAddr_edgelist.csv"
}

def inspect_file(name, path):
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    if not path.exists():
        print(f"File not found: {path}")
        return

    # Read only 5 rows to avoid loading the entire dataset
    df = pd.read_csv(path, nrows=5)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.to_string(index=False))

    print("\nData types:")
    print(df.dtypes)

    print("\nPreview shape:", df.shape)


def main():
    for name, path in FILES.items():
        inspect_file(name, path)

    print("\nInspection completed.")
    print("No raw files modified.")
    print("No ML model trained.")


if __name__ == "__main__":
    main()
