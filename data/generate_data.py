"""
Generates synthetic accounts, devices, identifiers and transactions.
Plants fraud rings (+ look-alike innocent groups) so we know the ground truth.

Run:  python data/generate_data.py
Output: data/generated/*.csv
"""
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED); np.random.seed(SEED)

END = datetime(2026, 4, 1)           # "today" inside the dataset
START = END - timedelta(days=90)     # transactions happen in this window

N_SINGLES, N_FAMILIES, N_BUSINESSES, N_ROOMMATES, N_JOINT, N_SHG, N_RINGS = 3000, 350, 50, 50, 40, 40, 100

accounts, devices, acc_dev, identifiers, acc_idf, txns, truth = [], [], [], [], [], [], []
_next = {"acc": 1, "dev": 1, "idf": 1, "txn": 1}


def nid(kind):
    v = _next[kind]; _next[kind] += 1; return v


def new_account(created_at, kyc=None):
    a = nid("acc")
    accounts.append(dict(account_id=a, created_at=created_at, kyc_level=kyc or random.choice([1, 2, 2, 3]), status="ACTIVE"))
    return a


def new_device():
    d = nid("dev"); devices.append(dict(device_id=d, fingerprint=f"fp_{d:06x}")); return d


def new_identifier(kind):
    i = nid("idf"); identifiers.append(dict(identifier_id=i, type=kind, value_hash=f"h_{kind}_{i:06x}")); return i


def link_dev(a, d): acc_dev.append(dict(account_id=a, device_id=d))
def link_idf(a, i): acc_idf.append(dict(account_id=a, identifier_id=i))


def add_txn(src, dst, amount, ts, channel=None):
    txns.append(dict(txn_id=nid("txn"), src_account=src, dst_account=dst, amount=round(float(amount), 2),
                     ts=ts, channel=channel or random.choice(["UPI", "IMPS", "NEFT", "CARD"])))


def old_date():     # long-standing accounts
    return START - timedelta(days=random.randint(120, 1000))


def rand_ts(a=START, b=END):
    return a + timedelta(seconds=random.randint(0, int((b - a).total_seconds())))


def amount(mu=7.0, sigma=0.9):
    return np.random.lognormal(mu, sigma)


# ---------- 1. normal single accounts ----------
for _ in range(N_SINGLES):
    a = new_account(old_date() if random.random() < 0.85 else rand_ts(START, END - timedelta(days=10)))
    link_dev(a, new_device()); link_idf(a, new_identifier("phone"))
    truth.append(dict(account_id=a, group_type="single", true_group=None, is_fraud=False))

# ---------- 2. families: share a device (+ sometimes phone), few internal transfers ----------
g = 0
for _ in range(N_FAMILIES):
    g += 1; size = random.randint(2, 6); dev = new_device()
    phone = new_identifier("phone") if random.random() < 0.4 else None
    members = []
    for _ in range(size):
        a = new_account(old_date()); link_dev(a, dev)
        link_idf(a, phone if phone else new_identifier("phone"))
        members.append(a); truth.append(dict(account_id=a, group_type="family", true_group=g, is_fraud=False))
    for _ in range(random.randint(1, 6)):
        s, d = random.sample(members, 2); add_txn(s, d, amount(6.5, 0.8), rand_ts())

# ---------- 3. small businesses: look suspicious (shared ip/device, many internal txns, busy settlement days) but are innocent ----------
for _ in range(N_BUSINESSES):
    g += 1; size = random.randint(5, 10); ip = new_identifier("ip")
    office_dev = new_device() if random.random() < 0.3 else None
    members = []
    for _ in range(size):
        a = new_account(old_date()); link_idf(a, ip); link_idf(a, new_identifier("phone"))
        link_dev(a, office_dev if office_dev and random.random() < 0.6 else new_device())
        members.append(a); truth.append(dict(account_id=a, group_type="business", true_group=g, is_fraud=False))
    for _ in range(random.randint(25, 70)):          # supplier-chain style, spread over weeks
        s_, d_ = random.sample(members, 2); add_txn(s_, d_, amount(8.0, 0.8), rand_ts())
    if random.random() < 0.5:                         # settlement days: many transfers in one day, harmless fast cycles
        for _ in range(random.randint(1, 3)):
            day = rand_ts(START, END - timedelta(days=1))
            for _ in range(random.randint(8, 20)):
                s_, d_ = random.sample(members, 2); add_txn(s_, d_, amount(8.0, 0.5), day + timedelta(minutes=random.randint(0, 1400)))

# ---------- 3b. roommates / hostel friends: NEW accounts, shared device, bursts of bill-splitting (innocent, ring-like) ----------
for _ in range(N_ROOMMATES):
    g += 1; size = random.randint(3, 6); dev = new_device()
    w0 = rand_ts(START + timedelta(days=10), END - timedelta(days=5))
    members = []
    for _ in range(size):
        a = new_account(w0 - timedelta(days=random.randint(1, 25))); link_dev(a, dev); link_idf(a, new_identifier("phone"))
        members.append(a); truth.append(dict(account_id=a, group_type="roommates", true_group=g, is_fraud=False))
    for _ in range(random.randint(10, 30)):
        s_, d_ = random.sample(members, 2); add_txn(s_, d_, amount(6.8, 0.7), w0 + timedelta(minutes=random.randint(0, 60 * 24 * random.randint(2, 3))))

# ---------- 3c. joint families: many OLD accounts sharing one phone AND one device, steady internal transfers, festival-time bursts ----------
for _ in range(N_JOINT):
    g += 1; size = random.randint(5, 9); dev = new_device(); phone = new_identifier("phone")
    members = []
    for _ in range(size):
        a = new_account(old_date()); link_dev(a, dev); link_idf(a, phone)
        members.append(a); truth.append(dict(account_id=a, group_type="joint_family", true_group=g, is_fraud=False))
    for _ in range(random.randint(20, 60)):
        s_, d_ = random.sample(members, 2); add_txn(s_, d_, amount(7.5, 0.8), rand_ts())
    if random.random() < 0.5:
        day = rand_ts(START, END - timedelta(days=1))
        for _ in range(random.randint(8, 18)):
            s_, d_ = random.sample(members, 2); add_txn(s_, d_, amount(7.5, 0.6), day + timedelta(minutes=random.randint(0, 1400)))

# ---------- 3d. self-help groups / staff: many old accounts registered with ONE leader phone, own devices, quiet transfers (innocent look-alike of mule rings) ----------
for _ in range(N_SHG):
    g += 1; size = random.randint(6, 12); phone = new_identifier("phone")
    members = []
    for _ in range(size):
        a = new_account(old_date() if random.random() < 0.85 else rand_ts(START, END - timedelta(days=20)), kyc=random.choice([1, 1, 2, 2, 3])); link_dev(a, new_device()); link_idf(a, phone if random.random() < 0.9 else new_identifier("phone"))
        members.append(a); truth.append(dict(account_id=a, group_type="self_help_group", true_group=g, is_fraud=False))
    treasurer = members[0] if random.random() < 0.5 else None
    for _ in range(random.randint(6, 16)):
        s_, d_ = random.sample(members, 2)
        if treasurer and random.random() < 0.6 and s_ != treasurer: d_ = treasurer
        add_txn(s_, d_, amount(6.4, 0.6), rand_ts())

# ---------- 4. fraud rings (each ring has a difficulty 0 = obvious ... 1 = stealthy) ----------
for _ in range(N_RINGS):
    g += 1; size = random.randint(4, 12)
    d = random.random()
    mule = random.random() < 0.3                     # 'slow mule' ring: old accounts, own devices, only a shared phone, quiet transfers
    if mule: d = 1.0
    shared_dev = [new_device() for _ in range(random.choice([1, 1, 2]))]
    shared_phone = new_identifier("phone")
    window_len = timedelta(hours=6 + d ** 1.5 * 24 * 60)   # obvious rings burst in hours; stealthy ones run slowly over up to ~60 days
    w0 = rand_ts(START, END - window_len - timedelta(days=1))
    members = []
    for _ in range(size):
        created = old_date() if random.random() < (0.85 if mule else 0.7 * d) else w0 - timedelta(days=random.randint(1, 30))
        a = new_account(created, kyc=random.choice([1, 1, 2, 2, 3]))
        link_dev(a, random.choice(shared_dev) if (not mule and random.random() < 0.9 - 0.3 * d) else new_device())
        link_idf(a, shared_phone if random.random() < 0.85 else new_identifier("phone"))
        members.append(a); truth.append(dict(account_id=a, group_type="ring", true_group=g, is_fraud=True))
    n_cycles = random.randint(0, 1) if mule else max(0, int(round(random.gauss(7 - 6 * d, 1.5))))
    for _ in range(n_cycles):                         # money going round in circles, shrinking slightly
        k = random.randint(3, min(5, size)); cyc = random.sample(members, k); base = amount(random.uniform(7.0, 9.0), 0.5)
        t0 = w0 + timedelta(seconds=random.randint(0, int(window_len.total_seconds())))
        for i in range(k):
            add_txn(cyc[i], cyc[(i + 1) % k], base * (0.97 ** i), t0 + timedelta(minutes=random.randint(1, 120) * (i + 1)))
    collector = random.choice(members) if mule and random.random() < 0.5 else None
    for _ in range(random.randint(4, 10) if mule else random.randint(6, 20)):   # extra internal noise
        s_, d_ = random.sample(members, 2)
        if collector and random.random() < 0.6 and s_ != collector: d_ = collector
        add_txn(s_, d_, amount(7.0 if mule else 8.0, 0.8), w0 + timedelta(seconds=random.randint(0, int(window_len.total_seconds()))))

# ---------- 5. normal background traffic (everyone sends to random people) ----------
all_ids = [a["account_id"] for a in accounts]
for a in all_ids:
    for _ in range(np.random.poisson(12)):
        b = random.choice(all_ids)
        if b != a: add_txn(a, b, amount(), rand_ts())

# ---------- save ----------
out = Path(__file__).parent / "generated"; out.mkdir(exist_ok=True)
for name, rows in [("account", accounts), ("device", devices), ("account_device", acc_dev), ("identifier", identifiers),
                   ("account_identifier", acc_idf), ("txn", txns), ("ground_truth", truth)]:
    pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
print(f"accounts={len(accounts)} devices={len(devices)} txns={len(txns)} "
      f"fraud_rings={N_RINGS} fraud_accounts={sum(t['is_fraud'] for t in truth)}")
print("saved to", out)
