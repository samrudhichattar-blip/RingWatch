# RingWatch

> Graph-based blockchain fraud detection and wallet investigation platform — identifies potentially illicit wallets, uncovers suspicious Louvain communities, scores risk with tree-path explanations, and provides a 6-page investigator dashboard.

> **Dataset & Scope Note:** The real-world research track uses the public **Elliptic++ Actors Dataset** (Bitcoin wallet addresses, transaction-derived features, and research labels). It is **not** bank-confirmed money-mule data, and model scores are uncalibrated Random Forest scores unless explicitly calibrated.

---

## Features

- **Leakage-Safe Temporal Validation:** Evaluates chronological generalisation (`Time step <= 34` train vs. newly appearing wallets in `35..49` test), removing block-height/lifetime shortcuts and computing causal subgraph degrees.
- **Louvain Community Intelligence:** Runs connected component analysis and Louvain community detection across `822,942` wallets and `2.78M` undirected edges, surfacing `HIGH` / `MEDIUM` / `LOW` risk clusters by illicit concentration.
- **Composite Risk Scoring & Explanations:** Combines ML score, community illicit concentration, and 1-hop neighbor exposure with exact tree-path feature attributions (Saabas / TreeExplainer-style).
- **FastAPI Investigation API:** Search wallets, inspect 1-hop ego networks, explore communities, and pull real ablation/temporal analytics (`/elliptic/*`), alongside the original PostgreSQL synthetic ring-detection endpoints.
- **6-Page Investigator Dashboard:** Dark-navy/cyan Streamlit UI featuring Overview Dashboard, Network Explorer, Wallet Investigation, Community Intelligence, Model Analytics, and exportable Investigation Reports (Markdown & JSON).

---

## Tech Stack

- **Data & ML:** Python, Polars, Pandas, NumPy, NetworkX, Scikit-learn, Joblib
- **Backend:** FastAPI, Uvicorn, PostgreSQL (`psycopg2-binary`)
- **Frontend:** Streamlit, Plotly

---

## Architecture & Workflow

```mermaid
flowchart LR
    A["Elliptic++ Raw CSVs<br/>(822,942 wallets, 2.87M edges)"] --> B["Polars Cleaning & Parquet<br/>(920,691 wallet-time rows)"]
    B --> C["Graph Intelligence<br/>(Components + Louvain Communities)"]
    B --> D["Random Forest + Temporal Validation<br/>(Wallet-Disjoint & T_CUT=34)"]
    C --> E["Risk Engine & Tree-Path Explanations"]
    D --> E
    E --> F["FastAPI Backend (/elliptic/*)"]
    F --> G["6-Page Streamlit Intelligence Dashboard"]
```

---

## Evaluation Results (Elliptic++ Actors Dataset)

### 1. Wallet-Disjoint Ablation (Random Wallet Split)
| Experiment | Features | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Traditional only | 56 | 0.8118 | 0.8601 | 0.8353 | 0.9197 | 0.9906 |
| Graph only | 3 | 0.2400 | 0.7312 | 0.3614 | 0.4605 | 0.8691 |
| Combined RingWatch | 59 | 0.8215 | 0.8584 | 0.8396 | 0.9261 | 0.9912 |

### 2. Chronological Temporal Validation (`T_CUT = 34`, Unseen Future Wallets `t > 34`)
*Train: 172,903 wallets (`t <= 34`) | Test: 92,451 newly appearing wallets (`t > 34`)*

| Experiment | Features | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Temporal - All Features (Leaky) | 59 | 0.6154 | 0.4690 | 0.5323 | 0.5319 | 0.9012 |
| Temporal - Traditional (Leakage-Safe) | 49 | 0.3643 | 0.2311 | 0.2828 | 0.3136 | 0.8509 |
| Temporal - Combined (Full-Graph Deg) | 52 | 0.5719 | 0.4678 | 0.5146 | 0.4769 | 0.8656 |
| Temporal - Combined (Subgraph Deg, Safe) | 52 | 0.5457 | 0.4711 | 0.5057 | 0.4745 | 0.8701 |

**Key takeaway:** Removing block-height and lifetime shortcuts causes metrics to drop from the optimistic random-split baseline, while causal graph degree features (`in_degree`, `out_degree`, `total_degree`) provide a substantial lift (`+0.1609` PR-AUC, `+0.2229` F1) over traditional features alone on unseen future wallets.

---

## Getting Started

### Prerequisites
- Python 3.11+
- PostgreSQL 16 (optional — only needed for the synthetic ring-detection track)

### Installation (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-real-data.txt
```

### Environment Variables
Copy `.env.example` to `.env` and fill in your local PostgreSQL credentials if using the synthetic DB track. Never commit `.env`.

```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=ringwatch
DB_USER=ringwatch
DB_PASSWORD=change-me
```

### Usage
1. Run the Elliptic++ intelligence builders (one-time precomputation):
   ```powershell
   python data/real_elliptic/temporal_validation.py
   python data/real_elliptic/build_graph_intelligence.py
   python data/real_elliptic/build_wallet_risk_index.py
   ```
2. Start the FastAPI backend and Streamlit dashboard in two terminals (using `python -m` avoids stale `.venv` launcher paths if the folder is moved):
   ```powershell
   # Terminal 1
   python -m uvicorn backend.api.main:app --reload

   # Terminal 2
   python -m streamlit run frontend/dashboard.py
   ```
3. Open `http://localhost:8501` (Dashboard) or `http://127.0.0.1:8000/docs` (API docs).

---

## Folder Structure

```text
ringwatch/
├── backend/
│   ├── api/                 # FastAPI app (/elliptic/* + synthetic endpoints)
│   ├── db/                  # PostgreSQL schema, migrations, loader
│   ├── detection/           # Synthetic graph linking & ring detection
│   ├── elliptic/            # Elliptic++ risk engine, tree-path explainability & service
│   └── ml/                  # Synthetic feedback loop & model registry
├── benchmarks/              # PostgreSQL query & index benchmarks
├── data/
│   ├── generated/           # Synthetic CSV data
│   └── real_elliptic/       # Elliptic++ pipeline, temporal validation & graph intelligence
├── docs/                    # Evaluation charts & demo media
├── frontend/
│   └── dashboard.py         # 6-page Streamlit fraud intelligence dashboard
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Visuals & Demo

| Feedback Loop Simulation |
|---|
| ![Feedback Loop](docs/feedback_loop.png) |

> **Portfolio tip:** Record a 10–20s screen capture of the 6-page Streamlit dashboard (`Overview` → `Network Explorer` → `Wallet Investigation` → `Investigation Reports`), save it as `docs/demo.gif`, and embed `![Demo](docs/demo.gif)` at the top of this README.

---

## Limitations
- **Research Labels Only:** Elliptic++ contains Bitcoin blockchain wallet labels (`illicit`, `licit`, `unknown`), not bank-confirmed money-mule accounts.
- **Class Coverage:** `557,588` of `822,942` wallets are unlabeled (`unknown`); supervised metrics only evaluate labeled wallets.
- **Uncalibrated Scores:** Random Forest `predict_proba` outputs are used for ranking and triage, not as calibrated real-world fraud probabilities.
- **Community Context:** Belonging to a connected component or Louvain community with high illicit concentration is a triage signal, not proof of wrongdoing by every member.
