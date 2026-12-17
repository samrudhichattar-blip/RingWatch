
from pathlib import Path
import polars as pl
import networkx as nx
import time

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"

EDGE_FILE = PROCESSED / "AddrAddr_edgelist.parquet"
OUTPUT_FILE = PROCESSED / "full_graph_features.parquet"

def main():
    start = time.time()

    print("Loading complete edge dataset...")

    edges = pl.read_parquet(EDGE_FILE)

    print(f"Loaded {edges.height:,} edge rows")

    print("Building directed graph...")

    G = nx.from_pandas_edgelist(
        edges.to_pandas(),
        source="input_address",
        target="output_address",
        create_using=nx.DiGraph()
    )

    print("\nGraph summary")
    print("Nodes:", f"{G.number_of_nodes():,}")
    print("Unique directed edges:", f"{G.number_of_edges():,}")

    print("\nCalculating wallet features...")

    features = []

    for wallet in G.nodes():
        features.append({
            "address": wallet,
            "in_degree": G.in_degree(wallet),
            "out_degree": G.out_degree(wallet),
            "total_degree": G.degree(wallet)
        })

    feature_df = pl.DataFrame(features)

    feature_df.write_parquet(
        OUTPUT_FILE,
        compression="zstd"
    )

    print("\nSaved:", OUTPUT_FILE)
    print("Wallets analyzed:", f"{feature_df.height:,}")
    print(f"Total time: {time.time() - start:.2f} seconds")

if __name__ == "__main__":
    main()
