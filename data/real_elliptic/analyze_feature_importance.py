
from pathlib import Path
import joblib
import polars as pl
import pandas as pd

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"
MODELS = BASE / "models"

model = joblib.load(
    MODELS / "elliptic_random_forest.joblib"
)

train = pl.read_parquet(
    PROCESSED / "train_data.parquet"
)

feature_columns = [
    c for c in train.columns
    if c not in ["address", "class"]
]

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("\n========== TOP 20 IMPORTANT FEATURES ==========")
print(importance.head(20).to_string(index=False))

print("\n========== GRAPH FEATURE IMPORTANCE ==========")

graph_features = [
    "in_degree",
    "out_degree",
    "total_degree"
]

print(
    importance[
        importance["feature"].isin(graph_features)
    ].to_string(index=False)
)

importance.to_csv(
    PROCESSED / "feature_importance.csv",
    index=False
)

print("\nSaved feature importance results.")
