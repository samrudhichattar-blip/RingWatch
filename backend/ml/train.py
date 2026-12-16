"""
Cold start. Day one: we only know the 'seed' cases. Train on them, then judge on the held-out test groups.
Compares: hand-written rules, Isolation Forest (no labels), Random Forest (learns from seed labels).
Resets the model history and saves this model as v1.

Run:  python -m backend.ml.train
"""
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from backend.detection.graph_features import FEATURES, build_features
from backend.ml.feedback import assign_splits, evaluate, reset_models, save_model, train_model


def rule_score(f):
    """Baseline a human might write: fraction of 4 rules triggered."""
    rules = [f["n_fast_cycles"] >= 1, f["pct_new_accounts"] > 0.3, f["internal_txn_per_hour"] > 0.3, f["max_device_share"] >= 4]
    return sum(r.astype(int) for r in rules) / len(rules)


def row(name, y, s, thr):
    pred = (s >= thr).astype(int)
    return dict(model=name, roc_auc=round(roc_auc_score(y, s), 3), precision=round(precision_score(y, pred, zero_division=0), 3),
                recall=round(recall_score(y, pred, zero_division=0), 3))


def main():
    feats, _ = build_features()
    split = assign_splits(feats)
    X, y = feats[FEATURES], feats["is_fraud"]
    seed, test = split == "seed", split == "test"
    print(f"groups={len(feats)} | seed={seed.sum()} (fraud {y[seed].sum()}) | test={test.sum()} (fraud {y[test].sum()}) | pool={(split == 'pool').sum()}\n")

    iso = IsolationForest(n_estimators=300, contamination=0.15, random_state=42).fit(X[~test])      # no labels used
    rf = train_model(X[seed], y[seed])                                                           # learns from seed labels only
    s_iso = -iso.score_samples(X[test])
    table = pd.DataFrame([row("Rules (no ML)", y[test], rule_score(feats[test]), 0.5),
                          row("Isolation Forest", y[test], s_iso, pd.Series(s_iso).quantile(0.85)),
                          row(f"Random Forest (cold start, {seed.sum()} labels)", y[test], rf.predict_proba(X[test])[:, 1], 0.5)])
    print("Scores on the HELD-OUT test groups (never trained on):")
    print(table.to_string(index=False))

    reset_models()
    meta = save_model(rf, evaluate(rf, X[test], y[test]), n_train=int(seed.sum()), n_analyst_labels=0, note="cold start")
    print("\nsaved model v1:", {k: meta[k] for k in ("roc_auc", "precision", "recall")})


if __name__ == "__main__":
    main()
