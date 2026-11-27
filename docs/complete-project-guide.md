# Adaptive NLP MLOps — Complete Project Guide & Architecture
> **A Comprehensive Reference Guide for System Architecture, Toolchain, Datasets, Lifecycle, and Verification**

---

## 1. Executive Summary & Problem Statement

### The Problem
In real-world Natural Language Processing (NLP) deployments—such as sentiment analysis and content moderation on social media platforms like YouTube—models operate in dynamic environments. Over time, text distributions inevitably change:
- **Emergence of novel vocabulary:** Fast-evolving internet slang, abbreviations, and emojis.
- **Code-mixed multilingual patterns:** Hinglish (Hindi written phonetically in the Latin script) and mixed dialect phrasing.
- **Semantic and label drift:** Shifting sarcasm, contextual insults, or changes in how toxicity is expressed.

Standard software fails with explicit errors or crashes; machine learning models fail through **silent degradation**, making incorrect predictions without raising exceptions. Furthermore, retraining blindly without rigorous evaluation gates often causes **catastrophic forgetting** or breaks critical safety boundaries.

### The Solution
This project implements an enterprise-grade, **closed-loop Adaptive MLOps system** that:
1. Performs joint **Sentiment Analysis** (3-class: negative, neutral, positive) and **Toxicity Moderation** (binary: safe, toxic) using a unified multi-task DistilBERT transformer.
2. Continuously ingests streaming comments and calculates real-time **Maximum Mean Discrepancy ($\text{MMD}^2$)** and statistical distribution metrics against a validated baseline reference window.
3. Automatically triggers and orchestrates continuous retraining workflows using **Apache Airflow**.
4. Enforces **4 strict safety deployment gates** to prevent regressions before any model promotion.
5. Manages models through an auditable **MLflow Model Registry** with automatic, zero-downtime hot-reloading in the serving API.
6. Provides live observability via a **Grafana** dashboard and an interactive human-in-the-loop review interface in **Streamlit**.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Data & Pipeline Layer ["1. Data & Orchestration"]
        DVC["DVC (Data Version Control)<br/>Tracks data/raw, data/processed, data/drift"]
        AIRFLOW["Apache Airflow<br/>Schedules ingestion, drift checks & retraining DAG"]
    end

    subgraph Containerization ["2. Infrastructure Layer"]
        DOCKER["Docker & Docker Compose<br/>Isolates Postgres, MLflow, FastAPI, Streamlit, Grafana"]
    end

    subgraph Serving & Monitoring ["3. Serving & Observability"]
        FASTAPI["FastAPI Inference API<br/>Serves active 'production' model"]
        EVIDENTLY["Evidently AI & MMD² Engine<br/>Computes distribution shifts & KS statistics"]
        GRAFANA["Grafana Dashboard<br/>Real-time visual monitoring & alerts (Port 3001)"]
        DB[("SQLite / PostgreSQL<br/>Stores comments, embeddings & drift ledger")]
    end

    subgraph CI_CD_Retraining ["4. Continuous Training & Evaluation"]
        RETRAIN["Retraining Pipeline<br/>Fine-tunes DistilBERT on DVC data"]
        MLFLOW["MLflow Tracking & Registry<br/>Logs runs, metrics, parameters & stage aliases"]
        GATES["4 Safety Deployment Gates<br/>Artifact, Metric, Regression, Comparison"]
    end

    DVC --> RETRAIN
    AIRFLOW --> FASTAPI
    AIRFLOW --> EVIDENTLY
    FASTAPI --> DB
    EVIDENTLY --> DB
    DB --> GRAFANA
    EVIDENTLY -- Drift Detected --> AIRFLOW
    AIRFLOW --> RETRAIN
    RETRAIN --> MLFLOW
    MLFLOW --> GATES
    GATES -- Passed --> FASTAPI
```

---

## 3. Technology Stack: Rationale ("Why") & Implementation ("How")

| Technology | Category | Why We Used It (Engineering Rationale) | How It Is Implemented (Codebase Location) |
|---|---|---|---|
| **Python 3.11** | Core Runtime | Industry standard for modern machine learning, async APIs, and data science. | Root environment, virtualenv `.venv/` |
| **PyTorch & Hugging Face** | Deep Learning | Provides `distilbert-base-uncased` backbone, subword tokenizers, and multi-task optimization. | `src/nlp/model.py`, `src/training/trainer.py` |
| **DVC (Data Version Control)** | Data Versioning | Git cannot track gigabyte-scale datasets. DVC creates SHA256 checksums in `dvc.lock`, links data to Git commits, and caches pipeline stages. | `dvc.yaml`, `dvc.lock`, `data/processed/` |
| **Apache Airflow** | Workflow Orchestration | Replaces brittle terminal loops with production-grade DAGs featuring scheduling, retries, and conditional branching. | `dags/mlops_pipeline_dag.py` |
| **MLflow** | Experiment Tracking & Registry | Logs parameters, metrics (Macro-F1, Recall), model artifacts, and governs lifecycle aliases (`production`, `candidate`, `archived`). | `mlflow.db`, `src/training/tracking.py`, `src/training/registry.py` |
| **Evidently AI** | Statistical Drift Detection | Computes statistical tests (Kolmogorov-Smirnov test, Wasserstein distance) and generates interactive HTML/JSON drift reports. | `src/monitoring/evidently_report.py`, `reports/drift/` |
| **Grafana** | Real-Time Observability | Provides real-time dashboards visualizing drift events, MMD² distances, p-values, and model promotion history. | Port `3001`, `grafana-compose.yml`, `grafana_provisioning/` |
| **Docker & Compose** | Containerization | Eliminates "works on my machine" issues by isolating Postgres, MLflow, FastAPI, Streamlit, and Grafana in reproducible containers. | `Dockerfile`, `docker-compose.yml`, `grafana-compose.yml` |
| **FastAPI** | Model Serving REST API | Asynchronous, low-latency REST endpoints (`/predict/sentiment`, `/predict/toxicity`, `/health`) serving the active production model. | `src/api/main.py`, `src/api/routes/` |
| **Streamlit** | Human-in-the-Loop UI | Interactive web dashboard allowing developers and stakeholders to test live inference, monitor health, and review model registry stages. | `dashboard/app.py`, `dashboard/views/` |
| **SQLite / PostgreSQL** | Database Store | Relational storage for incoming comments, predictions, float16 embedding vectors, and the audit ledger of drift events. | `local.db` (local SQLite), `postgres` (Docker) |

---

## 4. Datasets Used

### 1. Sentiment Analysis Dataset: `cardiffnlp/tweet_eval`
- **Source:** Hugging Face Cardiff NLP TweetEval benchmark.
- **Task:** 3-class classification (`negative`, `neutral`, `positive`).
- **Volume:** 12,000 training, 2,000 validation, 3,000 test examples.
- **Rationale:** Authentic social media text featuring abbreviations, informal sentence structures, and slang, making it highly representative of live comment streams.

### 2. Toxicity Analysis Dataset: `Jigsaw Toxic Comment Classification Challenge`
- **Source:** Hugging Face (`thesofakillers/jigsaw-toxic-comment-classification-challenge`).
- **Task:** Binary classification (`safe` vs `toxic`).
- **Mapping:** In `src/data/preprocessing.py`, any comment flagged in any sub-category (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`) is mapped to `toxic` (1); otherwise `safe` (0).
- **Volume:** 20,000 examples (70% train, 10% validation, 20% test).

### 3. Live Streaming Ingestion: YouTube Data API v3 & Real Comments
- **Source:** Real-world comments retrieved via the YouTube Data API v3 adapter (`src/ingestion/youtube.py`), with local fallback to `data/sample/youtube_comments.csv`.

### 4. Controlled Drift Dataset: Synthetic Internet Slang & Hinglish
- **Location:** `data/drift/` (`train.parquet`, `test.parquet`, `window.parquet`).
- **Rationale:** Specifically constructed with romanized Hindi phrases (*"bhai ekdum bakwas video tha"*, *"mast content"*), Gen-Z slang, and emoji combinations to rigorously simulate genuine distribution shift in production.

### 5. Critical Safety Regression Suite
- **Location:** `data/regression/regression_cases.csv`.
- **Content:** 48 curated, difficult edge cases (sarcasm, profanity used as praise, direct insults, self-harm language).
- **Enforcement:** Zero tolerance on designated critical cases (`critical_cases: [r26, r30, r31, r46, r47, r48]`). Any candidate model that fails these cases is rejected immediately.

---

## 5. Model Architecture: Multi-Task DistilBERT

Deploying two standalone transformer models (one for sentiment and one for toxicity) would double memory footprint and API latency. We implemented a **shared-backbone Multi-Task Architecture**:

```
                       Input Text (e.g., YouTube Comment)
                                     │
                       Tokenization (max_length = 128)
                                     │
                  ┌──────────────────────────────────────┐
                  │   distilbert-base-uncased Encoder    │
                  │        (6 Transformer Layers)        │
                  └──────────────────────────────────────┘
                                     │
                        Mean Pooling [Batch, 768]
                                     │
         ┌───────────────────────────┼───────────────────────────┐
         │                           │                           │
         ▼                           ▼                           ▼
┌──────────────────┐       ┌──────────────────┐        ┌──────────────────┐
│  Sentiment Head  │       │  Toxicity Head   │        │ Mean Embeddings  │
│ Linear(768 → 3)  │       │ Linear(768 → 1)  │        │ (768-dim vector) │
│ (Neg, Neu, Pos)  │       │  (Safe / Toxic)  │        │ Saved to DB for  │
│  Cross-Entropy   │       │  BCEWithLogits   │        │ Drift Monitoring │
└──────────────────┘       └──────────────────┘        └──────────────────┘
```

- **Joint Multi-Task Loss:**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{sentiment}} + \lambda \cdot \mathcal{L}_{\text{toxicity}} \quad (\text{with } \lambda = 1.0)$$
- **Calibrated Toxicity Threshold:** Unlike naive models with a fixed 0.5 threshold, our trainer searches and stores the F1-optimal classification threshold computed on the **validation split** (stored in `metadata.json`).
- **In-Database Vector Storage:** The 768-dimensional mean-pooled embeddings are serialized as float16 byte buffers (1.5 KB per comment) and stored directly in the relational database, removing the overhead of managing a separate vector database.

---

## 6. End-to-End Lifecycle: Step-by-Step

```mermaid
sequenceDiagram
    autonumber
    actor User as User / YouTube Stream
    participant Ingest as Data Ingestion
    participant API as FastAPI / Serving
    participant DB as SQLite / PostgreSQL
    participant Mon as Drift Engine & Evidently
    participant Graf as Grafana Dashboard
    participant Flow as Airflow DAG
    participant Reg as MLflow Registry & Gates

    User->>Ingest: Stream comments or simulate drift batch
    Ingest->>API: Send comments for prediction
    API->>DB: Store predictions and 768-dim embeddings
    Mon->>DB: Read current window and compare to Reference Window
    Mon->>Mon: Compute MMD² + Total Variation + KS test
    Mon->>DB: Insert Drift Event (status: stable / warning / drift)
    DB->>Graf: Real-time queries update Grafana charts & table
    Note over Mon,Flow: Statistically significant drift detected (p < 0.05, MMD² > 0.09)
    Mon->>Flow: Trigger Retraining Pipeline
    Flow->>Reg: Train candidate model on DVC baseline + drift data
    Reg->>Reg: Run 4 Safety Gates (Artifact, Metrics, Regression, Comparison)
    Reg->>API: Promote candidate to 'production'; archive previous version
    API-->>User: Serve live traffic using updated model with zero downtime
```

### Step 1: Data Acquisition & Preprocessing (DVC Pipeline)
- Defined in `dvc.yaml`.
- Stage `download`: Fetches raw data from Hugging Face into `data/raw/`.
- Stage `prepare`: Cleans text, applies schema validation, deduplicates, and splits data into train/val/test Parquet files in `data/processed/`.
- DVC records exact cryptographic file hashes in `dvc.lock`.

### Step 2: Baseline Model Training
- In `src/training/baseline.py`, a TF-IDF vectorizer + Logistic Regression model is trained to establish an empirical performance baseline (Sentiment Macro-F1 ~0.519, Toxicity F1 ~0.722).

### Step 3: Multi-Task Transformer Training (`v1`)
- In `src/training/train.py`, the DistilBERT multi-task model is trained.
- Experiment runs, loss trajectories, hyperparameters, and evaluation metrics (Sentiment Macro-F1 = 0.675, Toxicity F1 = 0.792, Toxicity Recall = 0.808) are logged to **MLflow**.
- A reference window of 500 validated validation-set embeddings is constructed and saved to `artifacts/reference/v1.npz`.

### Step 4: Initial Bootstrap Model Promotion
- The initial model (`v1`) passes the safety gates and is assigned the `@production` alias in the MLflow Model Registry.

### Step 5: Live Inference Serving via FastAPI & Streamlit UI
- **FastAPI** (`http://127.0.0.1:8080`) queries the MLflow Model Registry, downloads the `@production` model into memory, and exposes high-speed REST endpoints.
- **Streamlit** (`http://localhost:8501`) provides an interactive interface for live predictions, latency benchmarking, and model registry inspection.

### Step 6: Real-World Ingestion & Drift Simulation
- Live comments or simulated drift batches (`scripts/simulate_drift.py`) containing slang and Hinglish enter the system.
- The API computes predictions and saves both prediction probabilities and 768-dimensional float16 embeddings to `local.db`.

### Step 7: Statistical Drift Detection Engine
The `DriftDecisionEngine` (`src/monitoring/drift.py`) evaluates multiple statistical signals:
1. **Embedding Distribution Shift ($\text{MMD}^2$ with RBF Kernel):**
   $$\text{MMD}^2(P, Q) = \frac{1}{m^2}\sum_{i,j} k(x_i, x_j) - \frac{2}{mn}\sum_{i,j} k(x_i, y_j) + \frac{1}{n^2}\sum_{i,j} k(y_i, y_j)$$
   A 200-iteration permutation test computes the statistical significance ($p < 0.05$ and $\text{MMD}^2 \ge 0.09$ indicates statistically significant drift).
2. **Language Total Variation (TV):** Measures divergence in Romanized/English language proportions.
3. **Prediction Distribution TV:** Detects shifts in label distributions.
4. **Evidently AI:** Generates Kolmogorov-Smirnov test reports in `reports/drift/`.
5. When drift is confirmed, a **Drift Event** is recorded in the `drift_events` table with `status = 'drift'` and `retraining_status = 'pending'`.

### Step 8: Real-Time Observability in Grafana
- Grafana container (`mlops-grafana-1`) mounts `local.db` and queries the database every few seconds.
- Pre-provisioned dashboard (`grafana_provisioning/dashboards/mlops_drift.json`) renders:
  - Total drift events counter and active production version badge.
  - Live time-series graph tracking MMD² distance against the 0.09 threshold.
  - Complete drift events table detailing p-values, distance metrics, and promotion status.

### Step 9: Workflow Orchestration via Apache Airflow
- In `dags/mlops_pipeline_dag.py`, Airflow schedules and monitors the end-to-end continuous training workflow:
  - `ingest_incoming_comments` $\to$ `detect_data_drift` $\to$ `evaluate_drift_branch`.
  - Conditional branch: If drift is detected, Airflow initiates the `trigger_retraining_pipeline` task; otherwise, it logs a steady state.

### Step 10: Retraining & The 4 Governed Safety Gates
Retraining combines baseline data with curated drifted batches. To protect against performance regression, the candidate model must pass **4 safety gates** (`src/evaluation/promotion.py`):
1. **Gate 1 (Artifact Integrity Gate):** Verifies that all model weight files, tokenizer files, and config metadata exist and are uncorrupted.
2. **Gate 2 (Minimum Metrics Gate):** Enforces minimum absolute thresholds:
   - Sentiment Macro-F1 $\ge 0.60$
   - Toxicity F1 $\ge 0.65$
   - Toxicity Recall $\ge 0.60$
3. **Gate 3 (Safety Regression Gate):** Tests the 48 curated regression cases in `data/regression/regression_cases.csv`. Zero failures are permitted on designated critical cases (`critical_cases: [r26, r30, r31, r46, r47, r48]`).
4. **Gate 4 (Production Comparison Gate):** Directly compares the candidate against the currently deployed production model. The candidate **cannot** degrade Toxicity Recall by $> 0.03$ or Sentiment Macro-F1 by $> 0.02$.

### Step 11: Governed Model Promotion & Zero-Downtime Reload
- When all gates pass:
  - In MLflow Model Registry, the `@production` alias is transitioned to the new model (e.g. `v2`).
  - The previous model is assigned the `@archived` alias.
  - The drift event in the database is updated to `status = 'promoted'`.
  - FastAPI detects the alias change and reloads model weights in memory without dropping active API requests.

---

## 7. Verification & Live Demonstration Guide

To showcase the complete working system to an instructor or examiner:

### 1. View Observability in Grafana
- Ensure Docker container is running:
  ```powershell
  docker compose -f grafana-compose.yml up -d
  ```
- Open browser: `http://localhost:3001`
- Navigate to **Dashboards $\to$ MLOps Drift Monitoring Dashboard** to display the real-time MMD² chart, drift events, and model promotion milestones.

### 2. Verify Data Lineage with DVC
- View the computational graph:
  ```powershell
  .venv\Scripts\dvc.exe dag
  ```
- Check DVC status:
  ```powershell
  .venv\Scripts\dvc.exe status
  ```

### 3. Inspect Apache Airflow DAG
- Open `dags/mlops_pipeline_dag.py` to demonstrate the automated continuous training DAG, task dependencies, XCom communication, and conditional branching logic.

### 4. Run the Model Serving REST API
- Start FastAPI:
  ```powershell
  .venv\Scripts\python.exe -m uvicorn src.api.main:app --port 8080 --reload
  ```
- Open Swagger documentation: `http://127.0.0.1:8080/docs` to test `/predict/sentiment` and `/predict/toxicity`.

### 5. Launch the Streamlit Interactive Dashboard
- Run Streamlit:
  ```powershell
  .venv\Scripts\streamlit.exe run dashboard/app.py
  ```
- Open browser: `http://localhost:8501` to test interactive prediction, inspect reference windows, and review the Model Registry.

### 6. Review MLflow & Drift Reports
- Open `reports/drift/` to view interactive Evidently AI HTML reports.
- Inspect `mlflow.db` and the database `model_events` table showing the audit trail from version `v1` to `v2`.
