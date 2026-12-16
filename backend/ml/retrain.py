"""
Feedback loop: retrain using seed cases + analyst decisions, measure on the held-out test groups, save as the next version.
Held-out test groups are NEVER trained on, even if an analyst reviewed them.

Run:  python -m backend.ml.retrain
"""
from backend.db.conn import connect
from backend.detection.graph_features import FEATURES, build_features, load_from_db
from backend.ml.feedback import assign_splits, evaluate, history, save_model, train_model


def retrain():
    feats, _ = build_features(load_from_db())
    split = assign_splits(feats)
    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT group_key, decision FROM analyst_label")
            decisions = dict(cur.fetchall())
    finally:
        conn.close()

    y = feats["is_fraud"].copy()                                           # seed groups: confirmed historical cases
    analyst = feats["group_key"].map(decisions)
    use_analyst = analyst.notna() & (split == "pool")                       # test groups are excluded on purpose
    y[use_analyst] = (analyst[use_analyst] == "FRAUD").astype(int)
    train = (split == "seed") | use_analyst
    test = split == "test"
    if y[train].nunique() < 2: raise ValueError("Need both fraud and non-fraud examples to train")

    previous = history()[-1] if history() else None
    model = train_model(feats.loc[train, FEATURES], y[train])
    meta = save_model(model, evaluate(model, feats.loc[test, FEATURES], feats.loc[test, "is_fraud"]),
                      n_train=int(train.sum()), n_analyst_labels=int(use_analyst.sum()), note="retrained with analyst decisions")
    return {"new": meta, "previous": previous}


if __name__ == "__main__":
    print(retrain())
