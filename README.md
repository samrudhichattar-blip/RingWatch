# RingWatch: Fraud Ring Detector

Finds groups of linked accounts that move money in circles, scores them with ML, explains why, and **learns from analyst decisions**.
Backend-first (PostgreSQL + FastAPI + scikit-learn) with an analyst dashboard (Streamlit).

> All data is synthetic (planted rings plus look-alike innocent groups). Numbers below show how the system behaves, not real-world accuracy.

## Setup (VS Code)
1. Install Python 3.11+, PostgreSQL 16, Git. Create DB + user (`ringwatch` / `ringwatch`), see `.env.example`.
2. In the project folder:
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
3. Database (fresh install uses `schema.sql`; if you already have the earlier version, also run the migration once):
```bash
psql -h localhost -U ringwatch -d ringwatch -f backend/db/schema.sql                       # fresh DB only
psql -h localhost -U ringwatch -d ringwatch -f backend/db/migrations/002_feedback.sql      # existing DB
```
4. Data, model, detection:
```bash
python data/generate_data.py
python -m backend.db.load_to_postgres
python -m backend.ml.train                  # cold start: model v1, scored on held-out groups
python -m backend.detection.run_detection   # save rings + alerts
```
5. Run (two terminals):
```bash
uvicorn backend.api.main:app --reload       # API docs: http://127.0.0.1:8000/docs
streamlit run frontend/dashboard.py         # dashboard: http://localhost:8501
```
6. Evidence for the feedback loop (no database needed): `python -m backend.ml.simulate_feedback`
7. Database benchmark (100k, 500k, 1M transactions, with and without indexes): `python -m benchmarks.run_benchmark`

## How it works
```
accounts, devices, phones, txns (PostgreSQL)
   -> link accounts that share a device/phone  -> groups
   -> features per group (size, account age, fast money cycles, collector account, speed ...)
   -> Random Forest risk score + plain-language reasons -> ring / alert tables
   -> analyst: FRAUD / NOT FRAUD  -> analyst_label table
   -> retrain with those labels -> new model version -> re-score
```

## Honest evaluation
- **Splits:** `seed` 6% (confirmed historical cases), `pool` 64% (new groups analysts review), `test` 30% held out. Test groups are never trained on, even if an analyst reviews them.
- **Cold start (model v1, ~37 labels), held-out test:** Rules AUC 0.53, Isolation Forest AUC 0.76, Random Forest AUC 0.97 / precision 0.88 / recall 0.70.
- **Feedback loop (simulation, mean of 8 runs, 15 decisions per round, 5% analyst error):** reviewing the top-risk queue lifts recall from 0.53 to 0.90 and precision from 0.79 to 0.98 after 90 decisions. Random review reaches recall 0.80, precision 0.92. See `docs/feedback_loop.png`.
- **Limits:** synthetic data; simulated analysts; ~30 fraud groups in each test set, so single runs are noisy (hence averaging). An early version of the generator let a single feature give the answer away (fraud rings were unrealistically bursty), which is why look-alike groups (roommates, joint families, self-help groups, slow mule rings) were added.

## Benchmarks
`python -m benchmarks.run_benchmark` builds 100k / 500k / 1M skewed transactions in a separate `bench` schema and times four detection queries
(one account's history, money flow inside a 12-account ring, top senders in a day, fan-in) with only the primary key vs. with composite indexes
`(src_account, ts)`, `(dst_account, ts)`, `(ts)`. It writes `docs/benchmarks.md`, `.csv` and `.png`. Results depend on your machine, so quote your own numbers.

## API
| Endpoint | Purpose |
|---|---|
| `GET /health` | DB check |
| `POST /detect/run?threshold=0.5` | score groups with the latest model, rebuild rings + alerts (decisions are kept) |
| `GET /rings?min_score=&status=` | ranked list with severity and reasons |
| `GET /rings/{id}` | members + money-flow edges (graph-ready) |
| `POST /alerts/{id}/decision` | analyst marks FRAUD / NOT_FRAUD (saved as a training label) |
| `GET /model/status` | model versions and metrics, number of analyst decisions |
| `POST /model/retrain` | retrain from decisions, then re-score |
| `GET /reports/summary` | counts by status/severity, top shared devices |

## Folders
- `data/generate_data.py` synthetic data generator
- `backend/db/` schema, migrations, loader
- `backend/detection/` graph linking, features, detection run
- `backend/ml/` splits, training, retraining, simulation, model registry
- `backend/api/` FastAPI
- `frontend/dashboard.py` Streamlit dashboard (Overview, Alert queue with graph, Model)
- `benchmarks/` index/scale benchmark
- `docs/` evaluation chart and results

## Next steps
1. SHAP reasons per alert (current reasons compare against a typical group)
2. SQL report pack and a 2-page case study
3. Run the benchmark on your machine and add the table to this README
4. Docker for the backend, README screenshots
