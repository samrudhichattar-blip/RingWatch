
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent / "raw"

CLASS_FILE = BASE / "wallets_classes.csv"
EDGE_FILE = BASE / "AddrAddr_edgelist.csv"

CHUNK_SIZE = 250_000


def inspect_labels():
    print("\n========== WALLET LABEL ANALYSIS ==========")

    counts = {}

    for chunk in pd.read_csv(
        CLASS_FILE,
        chunksize=CHUNK_SIZE,
        dtype={"address": "string", "class": "int64"}
    ):
        values = chunk["class"].value_counts()

        for label, count in values.items():
            counts[int(label)] = counts.get(int(label), 0) + int(count)

    meanings = {
        1: "Illicit",
        2: "Licit",
        3: "Unknown"
    }

    total = sum(counts.values())

    for label, meaning in meanings.items():
        count = counts.get(label, 0)
        percentage = count / total * 100 if total else 0

        print(
            f"{meaning}: {count:,} "
            f"({percentage:.2f}%)"
        )

    print(f"Total wallets: {total:,}")


def inspect_edges():
    print("\n========== WALLET CONNECTION ANALYSIS ==========")

    total_edges = 0
    self_loops = 0
    missing_values = 0

    for chunk in pd.read_csv(
        EDGE_FILE,
        chunksize=CHUNK_SIZE,
        dtype="string"
    ):
        total_edges += len(chunk)

        missing_values += int(
            chunk[["input_address", "output_address"]]
            .isna()
            .sum()
            .sum()
        )

        self_loops += int(
            (
                chunk["input_address"]
                == chunk["output_address"]
            ).sum()
        )

    print(f"Total edges: {total_edges:,}")
    print(f"Self-loops: {self_loops:,}")
    print(f"Missing address values: {missing_values:,}")


if __name__ == "__main__":
    inspect_labels()
    inspect_edges()

    print("\nDataset summary completed.")
