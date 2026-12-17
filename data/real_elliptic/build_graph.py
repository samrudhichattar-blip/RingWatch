
from pathlib import Path
import pandas as pd
import networkx as nx

# Dataset location
DATA_DIR = Path(__file__).parent / "raw"

EDGE_FILE = DATA_DIR / "AddrAddr_edgelist.csv"

# Start with a manageable sample
SAMPLE_SIZE = 200_000

print("Loading a sample of wallet connections...")

edges = pd.read_csv(
    EDGE_FILE,
    nrows=SAMPLE_SIZE,
    dtype=str
)

print(f"Loaded edges: {len(edges):,}")

# Build a directed graph
G = nx.from_pandas_edgelist(
    edges,
    source="input_address",
    target="output_address",
    create_using=nx.DiGraph()
)

print("\n========== GRAPH SUMMARY ==========")
print("Nodes (wallets):", f"{G.number_of_nodes():,}")
print("Edges (connections):", f"{G.number_of_edges():,}")
print("Is directed:", nx.is_directed(G))

# Basic graph measurements
print("\n========== GRAPH FEATURES ==========")
print("Average degree:", round(
    sum(dict(G.degree()).values()) / G.number_of_nodes(), 2
))

print("Weakly connected components:",
      nx.number_weakly_connected_components(G))

print("Largest component size:",
      max(len(c) for c in nx.weakly_connected_components(G)))

print("\nGraph analysis completed.")

