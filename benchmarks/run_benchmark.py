"""
Database benchmark: how do the fraud-detection queries scale from 100k to 1M transactions, with and without indexes?

Uses a separate schema ("bench") inside your ringwatch database, so your real tables are untouched.
Rows are generated inside PostgreSQL with generate_series (fast), with skew so some accounts are 'busy'.

Run:  python -m benchmarks.run_benchmark                (sizes 100k, 500k, 1M)
      python -m benchmarks.run_benchmark --sizes 100000 200000
Output: docs/benchmarks.md, docs/benchmarks.csv, docs/benchmarks.png
"""
import argparse
import random
import statistics
import time
from datetime import datetime, timedelta

import pandas as pd

from backend.db.conn import connect

INDEXES = {
    "idx_b_src_ts": "CREATE INDEX idx_b_src_ts ON bench.txn (src_account, ts)",
    "idx_b_dst_ts": "CREATE INDEX idx_b_dst_ts ON bench.txn (dst_account, ts)",
    "idx_b_ts": "CREATE INDEX idx_b_ts ON bench.txn (ts)",
}
T0, DAYS = datetime(2026, 1, 1), 90


def setup(cur, n_txn):
    n_acc = max(10_000, n_txn // 15)
    cur.execute("DROP SCHEMA IF EXISTS bench CASCADE; CREATE SCHEMA bench")
    cur.execute("CREATE TABLE bench.txn (txn_id BIGINT PRIMARY KEY, src_account INT NOT NULL, dst_account INT NOT NULL, "
                "amount NUMERIC(14,2) NOT NULL, ts TIMESTAMP NOT NULL)")
    t = time.perf_counter()
    cur.execute("""INSERT INTO bench.txn
                   SELECT g, 1 + floor(%(n)s * random() ^ 2)::int, 1 + floor(%(n)s * random() ^ 2)::int,
                          round((random() * 10000)::numeric, 2), %(t0)s::timestamp + random() * interval '90 days'
                   FROM generate_series(1, %(m)s) g""", {"n": n_acc, "t0": T0, "m": n_txn})
    load_s = time.perf_counter() - t
    cur.execute("ANALYZE bench.txn")
    return n_acc, load_s


def make_queries(cur, n_acc):
    """Parameters are drawn from busy accounts, so every query does real work."""
    cur.execute("SELECT src_account FROM bench.txn TABLESAMPLE SYSTEM (1) LIMIT 400")
    pool = [r[0] for r in cur.fetchall()] or list(range(1, 50))
    rnd = random.Random(7)
    day = lambda k: (T0 + timedelta(days=k), T0 + timedelta(days=k + 1))
    week = lambda k: (T0 + timedelta(days=k), T0 + timedelta(days=k + 7))

    def q1():
        a, (s, e) = rnd.choice(pool), week(rnd.randint(0, 80))
        return "SELECT count(*), sum(amount) FROM bench.txn WHERE src_account=%s AND ts>=%s AND ts<%s", (a, s, e)

    def q2():
        ring = rnd.sample(pool, 12)
        return ("SELECT src_account, dst_account, count(*), sum(amount) FROM bench.txn "
                "WHERE src_account = ANY(%s) AND dst_account = ANY(%s) GROUP BY 1, 2", (ring, ring))

    def q3():
        s, e = day(rnd.randint(0, 85))
        return ("SELECT src_account, count(*) c FROM bench.txn WHERE ts>=%s AND ts<%s GROUP BY 1 ORDER BY c DESC LIMIT 10", (s, e))

    def q4():
        s, e = day(rnd.randint(0, 85))
        return ("SELECT dst_account, count(DISTINCT src_account) FROM bench.txn WHERE ts>=%s AND ts<%s "
                "GROUP BY 1 HAVING count(DISTINCT src_account) >= 4 ORDER BY 2 DESC LIMIT 10", (s, e))

    return {"Q1 one account, 7 days": q1, "Q2 money flow inside a 12-account ring": q2,
            "Q3 top senders in one day": q3, "Q4 fan-in: many senders, one receiver": q4}


def timeit(cur, make, runs=7):
    cur.execute(*make()); cur.fetchall()                       # warm-up
    times = []
    for _ in range(runs):
        sql, params = make()
        t = time.perf_counter(); cur.execute(sql, params); cur.fetchall(); times.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(times), 2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sizes", type=int, nargs="+", default=[100_000, 500_000, 1_000_000])
    ap.add_argument("--keep", action="store_true", help="keep the bench schema afterwards")
    args = ap.parse_args()
    rows = []
    conn = connect(); conn.autocommit = True
    cur = conn.cursor()
    for n in args.sizes:
        n_acc, load_s = setup(cur, n)
        queries = make_queries(cur, n_acc)
        print(f"\n{n:,} transactions, {n_acc:,} accounts (loaded in {load_s:.1f}s)")
        for label, make in queries.items():
            rows.append(dict(txns=n, query=label, indexes="none (primary key only)", ms=timeit(cur, make)))
        build = {}
        for name, ddl in INDEXES.items():
            t = time.perf_counter(); cur.execute(ddl); build[name] = time.perf_counter() - t
        cur.execute("ANALYZE bench.txn")
        for label, make in queries.items():
            rows.append(dict(txns=n, query=label, indexes="with indexes", ms=timeit(cur, make)))
        cur.execute("SELECT pg_size_pretty(pg_table_size('bench.txn')), pg_size_pretty(pg_indexes_size('bench.txn'))")
        tbl, idx = cur.fetchone()
        print(f"  table {tbl}, indexes {idx}, index build {sum(build.values()):.1f}s total")
        rows.append(dict(txns=n, query="(index build time, s)", indexes="with indexes", ms=round(sum(build.values()) * 1000, 2)))
    if not args.keep: cur.execute("DROP SCHEMA bench CASCADE")
    conn.close()

    df = pd.DataFrame(rows)
    q = df[~df["query"].str.startswith("(")]
    wide = q.pivot_table(index=["query", "txns"], columns="indexes", values="ms").reset_index()
    wide["speed-up"] = (wide["none (primary key only)"] / wide["with indexes"]).round(1)
    wide = wide.rename(columns={"none (primary key only)": "no index (ms)", "with indexes": "with index (ms)"})
    print("\n" + wide.to_string(index=False))
    df.to_csv("docs/benchmarks.csv", index=False)
    md = ["# Benchmark results\n", f"Median of 7 runs, PostgreSQL, run on {datetime.now():%Y-%m-%d}. Synthetic, skewed data. "
          "Indexes: (src_account, ts), (dst_account, ts), (ts).\n", wide.to_markdown(index=False) if hasattr(wide, "to_markdown") else wide.to_string(index=False)]
    open("docs/benchmarks.md", "w").write("\n".join(md))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, len(wide["query"].unique()), figsize=(4 * len(wide["query"].unique()), 3.4), sharey=False)
        for a, (name, g) in zip(ax if hasattr(ax, "__len__") else [ax], wide.groupby("query")):
            a.plot(g["txns"], g["no index (ms)"], marker="o", label="no index"); a.plot(g["txns"], g["with index (ms)"], marker="o", label="with index")
            a.set_yscale("log"); a.set_title(name, fontsize=8); a.set_xlabel("transactions"); a.set_ylabel("ms (log)")
        (ax[0] if hasattr(ax, "__len__") else ax).legend(); plt.tight_layout(); plt.savefig("docs/benchmarks.png", dpi=140)
    except ImportError:
        pass
    print("\nsaved docs/benchmarks.md, docs/benchmarks.csv, docs/benchmarks.png")


if __name__ == "__main__":
    main()
