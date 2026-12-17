
from pathlib import Path
import polars as pl
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"

INPUT_FILE = PROCESSED / "ringwatch_ml_dataset.parquet"

def main():
    print("Loading RingWatch dataset...")

    df = pl.read_parquet(INPUT_FILE)

    # Keep only known labels
    df = df.filter(pl.col("class").is_in([1, 2]))

    print("Known-label observations:", f"{df.height:,}")

    # Build a wallet-level split
    wallets = (
        df.select(["address", "class"])
        .unique()
    )

    train_wallets, test_wallets = train_test_split(
        wallets,
        test_size=0.20,
        random_state=42,
        stratify=wallets["class"].to_numpy()
    )

    train_addresses = train_wallets["address"].to_list()
    test_addresses = test_wallets["address"].to_list()

    train_df = df.filter(
        pl.col("address").is_in(train_addresses)
    )

    test_df = df.filter(
        pl.col("address").is_in(test_addresses)
    )

    train_df.write_parquet(
        PROCESSED / "train_data.parquet"
    )

    test_df.write_parquet(
        PROCESSED / "test_data.parquet"
    )

    print("\n========== SPLIT SUMMARY ==========")
    print("Training wallets:", len(train_wallets))
    print("Testing wallets:", len(test_wallets))
    print("Training records:", train_df.height)
    print("Testing records:", test_df.height)

    print("\nTraining labels:")
    print(train_df.group_by("class").len().sort("class"))

    print("\nTesting labels:")
    print(test_df.group_by("class").len().sort("class"))

    print("\nSaved training and testing datasets.")

if __name__ == "__main__":
    main()
