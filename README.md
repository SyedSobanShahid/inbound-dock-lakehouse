# Inbound Dock Lakehouse

**Predict which inbound trucks will wait at the dock, suggest better appointment slots, and check the plan with simulation, end to end on Databricks.**

A distribution center receives about 45 trucks on a weekday across 12 dock doors. When a truck waits more than 30 minutes at the gate, the warehouse pays detention fees and pushes labor into overtime. This project turns raw operational feeds into a daily, approvable plan: *these bookings will probably wait; move them here; here is the expected effect.*

Built for Databricks Free Edition (serverless, Unity Catalog). The data is synthetic, generated inside the project by a dock-queue simulator so that waits come from real congestion: busy doors, morning peaks and late carriers.

```mermaid
flowchart LR
    G[Generator<br/>13 weeks of ops files] -->|CSV into a UC Volume| B[Bronze<br/>Auto Loader, Delta]
    B --> S[Silver<br/>typed, deduplicated, validated<br/>quarantine table, MERGE upserts]
    S --> GO[Gold<br/>daily KPIs, congestion map,<br/>carrier scorecard, door use, zone balance]
    S --> F[Booking-time features<br/>leakage-safe carrier history]
    F --> M[MLflow<br/>2 models, time-based test]
    M -->|champion alias| UC[(UC Model Registry)]
    UC --> R[Tomorrow's plan<br/>risk scores + suggested moves]
    R --> MC[Monte Carlo check<br/>1,000 replays of the dock queue]
    GO --> D[AI/BI dashboard + Genie]
    MC --> D
```

## What it shows

| Area | How |
|---|---|
| Ingestion | Auto Loader (`cloudFiles`, `availableNow` trigger) from a Unity Catalog Volume into Bronze Delta tables; only new files are read on re-runs |
| Data quality | ANSI-safe parsing (`try_cast`, `try_to_timestamp`), rule-based quarantine table, amended bookings resolved by latest `booked_ts`, duplicate gate scans collapsed |
| Delta Lake | `MERGE INTO` upserts, `DESCRIBE HISTORY`, overwrite with schema evolution |
| Spark | window functions for congestion features (`rangeBetween` over the 2 hours before each booking) and leakage-safe carrier history (only visits ≥ 24 hours earlier) |
| ML | scikit-learn pipelines (logistic regression vs gradient boosting), time-based holdout, PR-AUC as the main metric because long waits are the minority |
| MLflow | every run tracked (params, metrics, signature, input example); best model registered in **Unity Catalog** with a `champion` alias |
| Decision support | greedy search that moves a booking only if it lowers expected long waits for the **whole day**; every move is `PENDING_PLANNER_APPROVAL` |
| Validation | Monte Carlo replay of the dock queue with carrier lateness and unload speeds estimated from history, the same random draws for both plans, 95% intervals |

## Run it (about 10 minutes)

1. Sign up for [Databricks Free Edition](https://www.databricks.com/learn/free-edition).
2. Bring the notebooks in, using either option:
   - **Git folder:** Workspace → Create → Git folder → paste `https://github.com/SyedSobanShahid/inbound-dock-lakehouse`.
   - **Import:** Workspace → Import → upload the five `.py` files from `notebooks/` into one folder. They open as notebooks.
3. Open `RUN_ALL`, attach **Serverless**, and click **Run all**.
4. Optional: build the dashboard from `dashboards/queries.sql` (Dashboards → Create → add each query as a dataset), and create a **Genie** space on the `gold_*` tables.

Everything lands in `<your workspace catalog>.inbound_ops`. To start over, set `RESET_DEMO = True` in `00_setup` and run again.

## Notebooks

| Notebook | What it does |
|---|---|
| `00_setup` | config, warehouse layout, dock-queue simulator, feature code (Spark for training, pandas for what-if) |
| `01_ingest_bronze_silver` | generate raw files → Auto Loader Bronze → validated Silver + quarantine + MERGE |
| `02_gold_and_model` | Gold KPI tables → features → two MLflow runs → register champion in Unity Catalog |
| `03_schedule_recommendations` | score tomorrow → suggest slot moves → Monte Carlo check → Gold results |
| `RUN_ALL` | runs 01 → 03 in order |

## Tables

`bronze_*` (raw, as delivered) · `silver_appointments`, `silver_visits`, `silver_putaway_tasks`, `silver_exceptions`, `silver_future_appointments`, `silver_quarantine` · `gold_daily_kpis`, `gold_hourly_congestion`, `gold_carrier_scorecard`, `gold_door_utilization`, `gold_zone_workload`, `gold_model_card`, `gold_tomorrow_risk`, `gold_slot_recommendations`, `gold_whatif_summary` · model `wait_risk_model@champion`

## Results

From a full run on Databricks Free Edition (serverless), December 15, 2026. Synthetic data, so these numbers show the method working, not a real warehouse's results.

**Data foundation (notebook 01)**

| Check | Rows |
|---|---|
| Bronze appointment rows (as delivered, incl. amendments) | 3,422 |
| Silver appointments after de-duplication | 3,322 |
| Quarantined: missing carrier / bad scheduled time / bad pallet count | 12 / 11 / 11 |
| Truck visits with an arrival · no-shows | 3,250 · 72 |
| Put-away tasks · receiving exceptions | 19,331 · 618 |

**Wait-risk model (notebook 02)**, test set = last 3 weeks, long-wait base rate 18%

| Model | Result |
|---|---|
| Champion | logistic regression, `workspace.inbound_ops.wait_risk_model` v1 |
| ROC-AUC · PR-AUC | 0.855 · 0.650 |
| Long waits caught by reviewing the riskiest 20% of bookings | 65% |

Logistic regression beat gradient boosting: the signal is mostly additive (door crowding, hour, carrier lateness) and the data is small.

**Tomorrow's plan (notebook 03)**: 52 bookings, 6 suggested moves, checked with 1,000 paired Monte Carlo replays

| Metric | As booked | With moves | Improvement (95% interval) |
|---|---|---|---|
| Average wait | 11.2 min | 5.4 min | 5.7 min (2.8 to 9.0) |
| 90th-percentile wait | 41.2 min | 23.1 min | 18.1 min (3.9 to 35.4) |
| Trucks waiting over 30 min | 8.3 | 4.1 | 4.2 (2.0 to 6.0) |

## Design choices

- **Synthetic but causal data.** Waits come from a queue simulation, not random noise, so the features have real signal and the what-if check is meaningful.
- **Features known at booking time only.** The model is useful the day before; nothing from the actual visit leaks in.
- **The model proposes, the simulation checks, a person approves.** The Monte Carlo replay never uses the model; it uses carrier lateness and unload speeds estimated from history. One honest caveat: the replay uses the same queue logic that generated the synthetic history, so on this data it is a consistency check, not proof. With real data you would validate against actual outcomes (for example, an A/B rollout by day).
- **One feature definition, two engines.** Spark builds training features; pandas reruns them inside the slot search. Notebook 03 asserts that both give identical values.

## Tests

- `tests/test_pandas_logic.py` runs the generator, model training, slot search and Monte Carlo cells with pandas stand-ins for Spark (needs only numpy, pandas, scikit-learn).
- `tests/run_local.py` is meant to run `RUN_ALL` with open-source Spark, Delta Lake and MLflow (Java 17, `pyspark`, `delta-spark`, `mlflow`). It has not been run yet.
