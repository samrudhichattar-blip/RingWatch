
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent
RAW_DIR = DATA_DIR / "raw"

# Load graph features and original wallet labels
graph_df = pd.read_csv(DATA_DIR / "wallet_graph_features.csv")

labels_df = pd.read_csv(
    RAW_DIR / "wallets_classes.csv",
    dtype={"address": str}
)

# Join using wallet address
merged = graph_df.merge(
    labels_df,
    left_on="wallet",
    right_on="address",
    how="left"
)

print("\n========== LABEL MATCHING ==========")
print("Graph wallets:", len(graph_df))
print("Matched labels:", merged["class"].notna().sum())
print("Unmatched wallets:", merged["class"].isna().sum())

# Compare graph features across known classes
known = merged[merged["class"].isin([1, 2])]

print("\n========== GRAPH FEATURES BY CLASS ==========")

summary = known.groupby("class").agg(
    wallet_count=("wallet", "count"),
    avg_in_degree=("in_degree", "mean"),
    avg_out_degree=("out_degree", "mean"),
    avg_total_degree=("total_degree", "mean"),
    median_total_degree=("total_degree", "median"),
    max_total_degree=("total_degree", "max")
)

summary.index = summary.index.map({
    1: "Illicit",
    2: "Licit"
})

print(summary.round(2))

# Save merged dataset
output = DATA_DIR / "labeled_graph_features.csv"
merged.to_csv(output, index=False)

print("\nSaved:", output)

