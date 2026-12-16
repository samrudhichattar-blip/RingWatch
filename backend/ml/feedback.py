"""
Core ML helpers: honest data splits, training, evaluation, and a tiny model registry (v1, v2, ...).

Splits (made once per dataset, stable between runs):
  seed   6%  the few confirmed historical cases the model has on day one
  pool  64%  new groups. Analysts review these; their decisions become extra training labels
  test  30%  held out. NEVER trained on (even if an analyst reviews them), only used to measure the model
"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score

MODEL_DIR = Path(__file__).parent / "models"
SEED_FRAC, TEST_FRAC = 0.06, 0.30


def assign_splits(feats, seed=0):
    """Stratified (keeps the fraud share equal in every split) and deterministic."""
    rng = np.random.RandomState(seed)
    split = pd.Series("pool", index=feats.index)
    for cls in (0, 1):
        idx = feats.index[feats["is_fraud"] == cls]
        idx = idx[np.argsort(feats.loc[idx, "group_key"].values)]
        order = rng.permutation(len(idx))
        n_seed, n_test = int(len(idx) * SEED_FRAC), int(len(idx) * TEST_FRAC)
        split.loc[idx[order[:n_seed]]] = "seed"
        split.loc[idx[order[n_seed:n_seed + n_test]]] = "test"
    return split


def train_model(X, y):
    return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", min_samples_leaf=2, random_state=42).fit(X, y)


def evaluate(model, X, y, thr=0.5):
    s = model.predict_proba(X)[:, 1]
    pred = (s >= thr).astype(int)
    return {"roc_auc": round(float(roc_auc_score(y, s)), 3),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 3),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 3)}


# ---------- tiny model registry ----------
def reset_models():
    MODEL_DIR.mkdir(exist_ok=True)
    for p in MODEL_DIR.glob("v*.*"): p.unlink()


def save_model(model, metrics, **extra):
    MODEL_DIR.mkdir(exist_ok=True)
    versions = [int(p.stem[1:]) for p in MODEL_DIR.glob("v*.json")]
    v = max(versions, default=0) + 1
    joblib.dump(model, MODEL_DIR / f"v{v}.joblib")
    meta = {"version": v, "trained_at": datetime.now().isoformat(timespec="seconds"), **metrics, **extra}
    (MODEL_DIR / f"v{v}.json").write_text(json.dumps(meta, indent=2))
    return meta


def history():
    return [json.loads(p.read_text()) for p in sorted(MODEL_DIR.glob("v*.json"), key=lambda p: int(p.stem[1:]))]


def load_latest():
    h = history()
    if not h: raise FileNotFoundError("No trained model. Run: python -m backend.ml.train")
    return joblib.load(MODEL_DIR / f"v{h[-1]['version']}.joblib"), h[-1]
