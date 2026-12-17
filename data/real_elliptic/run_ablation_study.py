
from pathlib import Path
import time
import numpy as np
import polars as pl
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"
OUTPUT = PROCESSED / "ablation_results.csv"

GRAPH_FEATURES = [
    "in_degree",
    "out_degree",
    "total_degree"
]

def evaluate(name, train, test, feature_columns):
    print(f"\n========== {name} ==========")

    X_train = train.select(feature_columns).to_numpy()
    X_test = test.select(feature_columns).to_numpy()

    y_train = (train["class"].to_numpy() == 1).astype(int)
    y_test = (test["class"].to_numpy() == 1).astype(int)

    # Equal total weight for every training wallet
    counts = (
        train.group_by("address")
        .len()
    )

    count_map = dict(
        zip(counts["address"], counts["len"])
    )

    weights = np.array([
        1.0 / count_map[a]
        for a in train["address"].to_list()
    ])

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    start = time.time()

    model.fit(
        X_train,
        y_train,
        sample_weight=weights
    )

    probabilities = model.predict_proba(X_test)[:, 1]

    # Aggregate time-step predictions to wallet level
    predictions = pl.DataFrame({
        "address": test["address"],
        "actual": y_test,
        "probability": probabilities
    })

    wallet_results = (
        predictions
        .group_by("address")
        .agg([
            pl.col("actual").first(),
            pl.col("probability").mean()
                .alias("probability")
        ])
    )

    actual = wallet_results["actual"].to_numpy()
    scores = wallet_results["probability"].to_numpy()
    predicted = (scores >= 0.5).astype(int)

    results = {
        "experiment": name,
        "features": len(feature_columns),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "pr_auc": average_precision_score(actual, scores),
        "roc_auc": roc_auc_score(actual, scores),
        "seconds": time.time() - start
    }

    print("Wallet precision:", round(results["precision"], 4))
    print("Wallet recall:", round(results["recall"], 4))
    print("Wallet F1:", round(results["f1"], 4))
    print("Wallet PR-AUC:", round(results["pr_auc"], 4))
    print("Wallet ROC-AUC:", round(results["roc_auc"], 4))
    print("Training time:", round(results["seconds"], 2), "seconds")

    return results


def main():
    print("Loading fixed training and testing datasets...")

    train = pl.read_parquet(PROCESSED / "train_data.parquet")
    test = pl.read_parquet(PROCESSED / "test_data.parquet")

    excluded = ["address", "class"]

    all_features = [
        c for c in train.columns if c not in excluded
    ]

    traditional_features = [
        c for c in all_features if c not in GRAPH_FEATURES
    ]

    experiments = [
        ("Traditional only", traditional_features),
        ("Graph only", GRAPH_FEATURES),
        ("Combined RingWatch", all_features)
    ]

    results = []

    for name, features in experiments:
        results.append(
            evaluate(name, train, test, features)
        )

    result_df = pd.DataFrame(results)

    result_df.to_csv(OUTPUT, index=False)

    print("\n========== FINAL ABLATION COMPARISON ==========")
    print(result_df.round(4).to_string(index=False))
    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
