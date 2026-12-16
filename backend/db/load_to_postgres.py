"""
Loads data/generated/*.csv into PostgreSQL (tables from schema.sql).
Run:  python -m backend.db.load_to_postgres
"""
import io
from pathlib import Path

import pandas as pd

from backend.db.conn import connect

DATA = Path(__file__).resolve().parents[2] / "data" / "generated"
ORDER = ["account", "device", "account_device", "identifier", "account_identifier", "txn", "ground_truth"]


def main():
    with connect() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE analyst_label, alert, ring_member, ring, ground_truth, txn, account_identifier, identifier, account_device, device, account RESTART IDENTITY CASCADE")
        for name in ORDER:
            df = pd.read_csv(DATA / f"{name}.csv")
            if "true_group" in df: df["true_group"] = df["true_group"].astype("Int64")
            buf = io.StringIO(); df.to_csv(buf, index=False); buf.seek(0)
            cur.copy_expert(f"COPY {name} ({','.join(df.columns)}) FROM STDIN WITH CSV HEADER", buf)
            print(f"loaded {name:20s} {len(df):>7} rows")
    print("done")


if __name__ == "__main__":
    main()
