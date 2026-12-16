"""
Step 1 of detection: find groups of linked accounts, then turn each group into a row of numbers (features).

  accounts that share a device or identifier  -> same connected component (a "group")
  group  -> features (size, cycles, speed, account age ...)  -> input for ML
"""
from pathlib import Path

import networkx as nx
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "generated"
AS_OF = pd.Timestamp("2026-04-01")


def load_csvs(path=DATA):
    return {n: pd.read_csv(path / f"{n}.csv", parse_dates=["created_at"] if n == "account" else ["ts"] if n == "txn" else [])
            for n in ["account", "account_device", "account_identifier", "identifier", "txn", "ground_truth"]}


def load_from_db():
    """Same tables as load_csvs(), but read from PostgreSQL."""
    import warnings
    from backend.db.conn import connect
    conn = connect()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            q = lambda sql: pd.read_sql(sql, conn)
            return {"account": q("SELECT account_id, created_at, kyc_level FROM account"),
                    "account_device": q("SELECT account_id, device_id FROM account_device"),
                    "account_identifier": q("SELECT account_id, identifier_id FROM account_identifier"),
                    "identifier": q("SELECT * FROM identifier"),
                    "txn": q("SELECT txn_id, src_account, dst_account, amount::float AS amount, ts, channel FROM txn"),
                    "ground_truth": q("SELECT account_id, group_type, is_fraud FROM ground_truth")}
    finally:
        conn.close()


def find_groups(d):
    """Connect accounts through shared devices / identifiers. Returns {account_id: group_id} for groups of size >= 2."""
    G = nx.Graph()
    G.add_nodes_from(("a", a) for a in d["account"]["account_id"])
    G.add_edges_from((("a", r.account_id), ("d", r.device_id)) for r in d["account_device"].itertuples())
    G.add_edges_from((("a", r.account_id), ("i", r.identifier_id)) for r in d["account_identifier"].itertuples())
    mapping, gid = {}, 0
    for comp in nx.connected_components(G):
        accs = [n[1] for n in comp if n[0] == "a"]
        if len(accs) >= 2:
            gid += 1
            for a in accs: mapping[a] = gid
    return mapping


def count_cycles(edges, max_len=5):
    """Money going round in circles, e.g. A->B->C->A (cycle length 3)."""
    D = nx.DiGraph(); D.add_edges_from(edges)
    return sum(1 for _ in nx.simple_cycles(D, length_bound=max_len))


def count_fast_cycles(internal_txns):
    """Cycles that close within one day. A slow cycle over 3 months can be normal (suppliers paying each other);
    money returning to the start within hours is not."""
    day = internal_txns["ts"].dt.floor("D")
    return sum(count_cycles(zip(g["src_account"], g["dst_account"])) for _, g in internal_txns.groupby(day))


def build_features(d=None):
    d = d or load_csvs()
    grp = find_groups(d)
    acc = d["account"].copy(); acc["group"] = acc["account_id"].map(grp)
    acc = acc.dropna(subset=["group"]); acc["group"] = acc["group"].astype(int)
    acc["age_days"] = (AS_OF - acc["created_at"]).dt.days

    dev = d["account_device"].merge(acc[["account_id", "group"]], on="account_id")
    idf = d["account_identifier"].merge(acc[["account_id", "group"]], on="account_id")
    dev_share = dev.groupby(["group", "device_id"]).size().groupby("group").max().rename("max_device_share")
    idf_share = idf.groupby(["group", "identifier_id"]).size().groupby("group").max().rename("max_identifier_share")
    n_devices = dev.groupby("group")["device_id"].nunique().rename("n_devices")

    t = d["txn"].copy()
    t["g_src"], t["g_dst"] = t["src_account"].map(grp), t["dst_account"].map(grp)
    touching = pd.concat([t.dropna(subset=["g_src"]).rename(columns={"g_src": "group"}),
                          t.dropna(subset=["g_dst"]).rename(columns={"g_dst": "group"})])
    total_txns = touching.drop_duplicates(["txn_id", "group"]).groupby("group").size().rename("total_txns")
    internal = t[(t["g_src"] == t["g_dst"]) & t["g_src"].notna()].copy(); internal["group"] = internal["g_src"].astype(int)
    agg = internal.groupby("group").agg(internal_txns=("txn_id", "size"), internal_amount=("amount", "sum"),
                                         avg_internal_amount=("amount", "mean"), first=("ts", "min"), last=("ts", "max"))
    agg["span_hours"] = (agg["last"] - agg["first"]).dt.total_seconds() / 3600
    agg["internal_txn_per_hour"] = agg["internal_txns"] / agg["span_hours"].clip(lower=1)
    recv = internal.groupby(["group", "dst_account"])["amount"].sum().groupby("group").max()
    agg["top_receiver_share"] = recv / agg["internal_amount"]          # 1.0 = all internal money flows into one account
    cycles = internal.groupby("group").apply(count_fast_cycles, include_groups=False).rename("n_fast_cycles")

    f = acc.groupby("group").agg(group_key=("account_id", "min"), size=("account_id", "size"), avg_age_days=("age_days", "mean"),
                                 pct_new_accounts=("age_days", lambda s: (s < 30).mean()), avg_kyc=("kyc_level", "mean"))
    f = f.join([dev_share, idf_share, n_devices, total_txns, agg.drop(columns=["first", "last"]), cycles]).fillna(0)
    f["internal_ratio"] = f["internal_txns"] / f["total_txns"].clip(lower=1)

    truth = d["ground_truth"].assign(group=lambda x: x["account_id"].map(grp)).dropna(subset=["group"])
    label = truth.groupby("group").agg(is_fraud=("is_fraud", "mean"), group_type=("group_type", "first"))
    f["is_fraud"] = (label["is_fraud"] > 0.5).astype(int); f["group_type"] = label["group_type"]   # labels: evaluation only
    return f.reset_index(), grp


FEATURES = ["size", "avg_age_days", "pct_new_accounts", "avg_kyc", "max_device_share", "max_identifier_share", "n_devices",
            "total_txns", "internal_txns", "internal_amount", "avg_internal_amount", "span_hours",
            "internal_txn_per_hour", "n_fast_cycles", "internal_ratio", "top_receiver_share"]

if __name__ == "__main__":
    feats, _ = build_features()
    print(feats.groupby("group_type")[["size", "n_fast_cycles", "internal_txn_per_hour", "pct_new_accounts"]].mean().round(2))
    print(feats["is_fraud"].value_counts())
