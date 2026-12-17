
from pathlib import Path
import pandas as pd
import networkx as nx

DATA_DIR = Path(__file__).parent / "raw"
EDGE_FILE = DATA_DIR / "AddrAddr_edgelist.csv"

edges = pd.read_csv(
    EDGE_FILE,
    nrows=200_000,
    dtype=str
)

G = nx.from_pandas_edgelist(
    edges,
    source="input_address",
    target="output_address",
    create_using=nx.DiGraph()
)

# Calculate wallet connection features
results = []

for wallet in G.nodes():
    results.append({
        "wallet": wallet,
        "in_degree": G.in_degree(wallet),
        "out_degree": G.out_degree(wallet),
        "total_degree": G.degree(wallet)
    })

wallet_df = pd.DataFrame(results)

# Sort by total number of connections
top_wallets = wallet_df.sort_values(
    "total_degree",
    ascending=False
).head(20)

print("\n========== TOP 20 CONNECTED WALLETS ==========")
print(top_wallets.to_string(index=False))

# Save results
output_file = Path(__file__).parent / "wallet_graph_features.csv"
wallet_df.to_csv(output_file, index=False)

print(f"\nSaved graph features to: {output_file}")
