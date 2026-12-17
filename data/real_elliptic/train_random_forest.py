
from pathlib import Path
import time
import joblib
import polars as pl
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"
MODELS = BASE / "models"

MODELS.mkdir(exist_ok=True)

def load_data(filename):
    return pl.read_parquet(PROCESSED / filename)

def main():
    start = time.time()

    print("Loading training and testing data...")

    train = load_data("train_data.parquet")
    test = load_data("test_data.parquet")

    excluded = ["address", "class"]

    feature_columns = [
        c for c in train.columns if c not in excluded
    ]

    X_train = train.select(feature_columns).to_numpy()
    X_test = test.select(feature_columns).to_numpy()

    # Illicit = 1, Licit = 0
    y_train = (train["class"].to_numpy() == 1).astype(int)
    y_test = (test["class"].to_numpy() == 1).astype(int)

    # Equal total weight per wallet
    wallet_counts = (
        train.group_by("address")
        .len()
    )

    count_map = dict(
        zip(wallet_counts["address"], wallet_counts["len"])
    )

    sample_weights = np.array([
        1.0 / count_map[address]
        for address in train["address"].to_list()
    ])

    print("\nTraining Random Forest...")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights
    )

    print("Training completed.")

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    print("\n========== OBSERVATION-LEVEL RESULTS ==========")

    print(classification_report(
        y_test,
        predictions,
        target_names=["Licit", "Illicit"],
        zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    print("PR-AUC:", round(
        average_precision_score(y_test, probabilities), 4
    ))

    print("ROC-AUC:", round(
        roc_auc_score(y_test, probabilities), 4
    ))

    # Aggregate predictions for each wallet
    evaluation = pl.DataFrame({
        "address": test["address"],
        "actual": y_test,
        "probability": probabilities
    })

    wallet_results = (
        evaluation
        .group_by("address")
        .agg([
            pl.col("actual").first(),
            pl.col("probability").mean()
                .alias("fraud_probability")
        ])
    )

    wallet_y = wallet_results["actual"].to_numpy()
    wallet_prob = wallet_results["fraud_probability"].to_numpy()
    wallet_pred = (wallet_prob >= 0.5).astype(int)

    print("\n========== WALLET-LEVEL RESULTS ==========")

    print(classification_report(
        wallet_y,
        wallet_pred,
        target_names=["Licit", "Illicit"],
        zero_division=0
    ))

    print("Wallet PR-AUC:", round(
        average_precision_score(wallet_y, wallet_prob), 4
    ))

    print("Wallet ROC-AUC:", round(
        roc_auc_score(wallet_y, wallet_prob), 4
    ))

    model_path = MODELS / "elliptic_random_forest.joblib"
    joblib.dump(model, model_path)

    print("\nModel saved:", model_path)
    print(f"Total execution time: {time.time() - start:.2f} seconds")

if __name__ == "__main__":
    main()
