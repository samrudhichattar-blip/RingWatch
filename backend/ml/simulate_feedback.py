"""
Does analyst feedback make the model better? Simulation with NO database needed.

Day one: the model only knows the small 'seed' set. Each round, analysts review K alerts from the 'pool'
and their decisions (5% of them wrong, like real people) are added to the training labels. We retrain and
measure on the held-out test groups. Two ways of choosing what analysts review are compared:
  top-risk queue : review the highest-scored unreviewed groups (what an alert queue does)
  random sample  : review random groups (reference)
Averaged over several random splits, because small data makes single runs noisy.

Run:  python -m backend.ml.simulate_feedback
"""
import numpy as np
import pandas as pd

from backend.detection.graph_features import FEATURES, build_features
from backend.ml.feedback import assign_splits, evaluate, train_model

ROUNDS, K, ERR, RUNS = 6, 15, 0.05, 8


def one_run(feats, run, strategy):
    rng = np.random.RandomState(100 + run)
    split = assign_splits(feats, seed=run)
    X, y = feats[FEATURES], feats["is_fraud"]
    seed, test = feats.index[split == "seed"], feats.index[split == "test"]
    unreviewed = list(feats.index[split == "pool"])
    labels = y.loc[seed].copy()
    out = []
    for r in range(ROUNDS + 1):
        model = train_model(X.loc[labels.index], labels)
        out.append(dict(run=run, strategy=strategy, decisions=r * K, **evaluate(model, X.loc[test], y.loc[test])))
        if r == ROUNDS: break
        if strategy == "top-risk queue":
            s = pd.Series(model.predict_proba(X.loc[unreviewed])[:, 1], index=unreviewed).sort_values(ascending=False)
            pick = list(s.index[:K])
        else:
            pick = list(rng.choice(unreviewed, K, replace=False))
        for i in pick:
            labels.loc[i] = y.loc[i] if rng.rand() > ERR else 1 - y.loc[i]      # analyst decision, sometimes wrong
            unreviewed.remove(i)
    return out


def main():
    feats, _ = build_features()
    rows = [r for run in range(RUNS) for strat in ("top-risk queue", "random sample") for r in one_run(feats, run, strat)]
    df = pd.DataFrame(rows)
    table = df.groupby(["strategy", "decisions"])[["roc_auc", "precision", "recall"]].mean().round(3)
    print(f"Held-out test results, mean of {RUNS} runs ({K} analyst decisions per round, {int(ERR * 100)}% analyst error):\n")
    print(table.to_string())
    table.to_csv("docs/feedback_results.csv")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        for k, m in enumerate(["roc_auc", "precision", "recall"]):
            for strat, g in df.groupby("strategy"):
                mean = g.groupby("decisions")[m].mean(); sd = g.groupby("decisions")[m].std()
                ax[k].plot(mean.index, mean.values, marker="o", label=strat); ax[k].fill_between(mean.index, mean - sd, mean + sd, alpha=0.15)
            ax[k].set_title(m.replace("_", " ")); ax[k].set_xlabel("analyst decisions used for training"); ax[k].set_ylim(0, 1.02)
        ax[0].legend(); plt.tight_layout(); plt.savefig("docs/feedback_loop.png", dpi=140)
        print("\nsaved docs/feedback_loop.png and docs/feedback_results.csv")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
