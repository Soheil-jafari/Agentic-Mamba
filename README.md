# Agentic-Mamba: Autonomous Risk & Intervention Engine

[![Live Demo](https://img.shields.io/badge/%F0%9F%9A%80%20Live%20Demo-Cloud%20Run-4285F4?style=for-the-badge)](https://agentic-mamba-107202674086.us-central1.run.app/docs)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B)](https://streamlit.io)
[![R²](https://img.shields.io/badge/R%C2%B2-0.987-brightgreen)](#model-performance)
[![Cloud Run](https://img.shields.io/badge/Deployed%20on-Google%20Cloud%20Run-4285F4?logo=google-cloud)](#deployment)

> **🚀 Live Demo:** <https://agentic-mamba-107202674086.us-central1.run.app/docs> — interactive Swagger UI on Google Cloud Run. First request may take ~15 s (cold start, scales to zero).

> **Decentralised Multi-Agent System for Industrial Predictive Maintenance.**
> A fleet of autonomous engine agents each run local Mamba SSM inference and SHAP analysis, then negotiate via a blackboard protocol to allocate the single maintenance crew to the highest-risk asset.

---

## What This Project Does

Agentic-Mamba simulates a real-world **industrial IoT fleet** scenario:

- **N turbofan engines** each have an autonomous AI agent running on the edge
- Each agent **only sees its own sensor data** (partial observability)
- Agents run **local Mamba SSM** to predict Remaining Useful Life (RUL)
- Agents run **local gradient-based SHAP** to identify degradation drivers
- Each agent submits a **bid** (metadata only — no raw sensor data) to a shared **Blackboard Bus**
- A **Coordinator Agent** reads all bids, scores them with a priority formula, and allocates the single maintenance crew to the winner
- The entire system is exposed via **FastAPI** and visualised in a **Streamlit dashboard**

This architecture directly implements concepts from **distributed AI, multi-agent systems, partial observability, and edge intelligence** — relevant to Industry 4.0 and PhD-level research in autonomous systems.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    ENGINE FLEET (Edge)                      │
│                                                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
│  │  Engine  1  │  │  Engine  2  │  │  Engine  N  │  ...    │
│  │  ─────────  │  │  ─────────  │  │  ─────────  │         │
│  │ 1. Sense    │  │ 1. Sense    │  │ 1. Sense    │         │
│  │    (local   │  │    (local   │  │    (local   │         │
│  │    DB only) │  │    DB only) │  │    DB only) │         │
│  │ 2. Mamba    │  │ 2. Mamba    │  │ 2. Mamba    │         │
│  │    Infer    │  │    Infer    │  │    Infer    │         │
│  │ 3. SHAP     │  │ 3. SHAP     │  │ 3. SHAP     │         │
│  │    (grad)   │  │    (grad)   │  │    (grad)   │         │
│  │ 4. Bid      │  │ 4. Bid      │  │ 4. Bid      │         │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘         │
│         │  (metadata only — no raw sensors)│                │
└─────────┼────────────────┼────────────────┼────────────────┘
          │                │                │
          ▼                ▼                ▼
    ┌─────────────────────────────────────────┐
    │         BLACKBOARD BUS (shared)         │
    │   EngineBid: unit_id, RUL, risk_score,  │
    │   risk_level, cost_of_failure,          │
    │   shap_urgency, top_features, argument  │
    └──────────────────┬──────────────────────┘
                       │
                       ▼
    ┌─────────────────────────────────────────┐
    │         COORDINATOR AGENT               │
    │  Priority = 0.35×risk + 0.30×(1-RUL/   │
    │            125) + 0.20×cost + 0.15×SHAP │
    │  → Ranks bids, selects winner,          │
    │    generates maintenance plan           │
    └──────────────────┬──────────────────────┘
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
  ┌───────────────┐       ┌─────────────────────┐
  │  FastAPI REST │       │  Streamlit Dashboard │
  │  /mas/...     │       │  Risk gauge + SHAP   │
  │  /predict     │       │  Intervention panel  │
  │  /agent/...   │       └─────────────────────┘
  └───────────────┘
```

### Partial Observability Guarantee

Raw sensor tensors **never leave the edge**. The `EngineBid` Pydantic schema enforces this at the protocol level — only scalar metadata crosses the bus. The Coordinator makes its decision without ever seeing a single raw sensor reading.

---

## Quick Start

There are **three** ways to try this project:

1. **🚀 Live demo on Cloud Run** — hit the public URL above, no install required. First call cold-starts in ~15 s.
2. **🐳 Local Docker** — `docker build -t agentic-mamba . && docker run -p 8080:8080 agentic-mamba`, then open <http://localhost:8080/docs>.
3. **🐍 Local Python** — clone, `pip install -r requirements.txt`, follow the 3-step workflow below.

### Prerequisites (local install)

- Python 3.11+
- PyTorch 2.1+ (CPU works; CUDA recommended for speed)
- Optional: OpenAI API key (only for LLM-enhanced coordinator rationale)

```bash
# Clone
git clone https://github.com/Soheil-jafari/Agentic-Mamba.git
cd Agentic-Mamba

# Install dependencies
pip install -r requirements.txt

# (GPU users) Replace with CUDA-enabled PyTorch:
# pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### 3-Step Workflow

```bash
# 1. Generate data + seed database
python scripts/setup_data.py

# 2. Train the Mamba SSM model (~2 min on GPU, ~10 min CPU)
python scripts/train_model.py

# 3. Run the MAS negotiation demo
python scripts/run_mas_demo.py
```

### Run with More Engines

```bash
# 10 engines competing
python scripts/run_mas_demo.py --n-engines 10

# Specific engine IDs
python scripts/run_mas_demo.py --unit-ids 1 3 5 7 9

# With LLM-generated rationale (requires OPENAI_API_KEY in .env)
python scripts/run_mas_demo.py --use-llm
```

---

## Command Reference

| Command | Description |
|---|---|
| `python scripts/setup_data.py` | Download or generate CMAPSS data + seed SQLite DB |
| `python scripts/train_model.py` | Train Mamba SSM + evaluate + save checkpoint |
| `python scripts/run_mas_demo.py` | Run fleet negotiation demo in terminal |
| `python scripts/run_agent_demo.py --no-llm` | Run single-engine LangChain agent demo |
| `make run` | Start FastAPI (port 8000) + Streamlit (port 8501) |
| `make test` | Run pytest with coverage |
| `make docker-up` | Build + launch full stack in Docker |

---

## Project Structure

```
Agentic-Mamba/
├── src/
│   ├── data/
│   │   ├── ingestion.py        # CMAPSS download / synthetic generation
│   │   ├── preprocessing.py    # Sliding windows, unit-holdout split, scaling
│   │   └── database.py         # SQLAlchemy ORM (SQLite)
│   ├── models/
│   │   ├── mamba_model.py      # Pure-PyTorch Mamba SSM (SSMCore → MambaBlock → MambaRegressor)
│   │   ├── trainer.py          # Training loop, early stopping, CUDA detection
│   │   └── evaluator.py        # RMSE, MAE, R², inference benchmarks
│   ├── mas/                    # ← Multi-Agent System (core contribution)
│   │   ├── communication_bus.py  # BlackboardBus, EngineBid, MaintenanceDecision
│   │   ├── agent_fleet.py        # EngineAgent (sense→infer→SHAP→bid), build_fleet()
│   │   ├── negotiation.py        # Priority scoring, rank_bids(), rule_based_rationale()
│   │   └── coordinator.py        # CoordinatorAgent: 4-phase negotiation workflow
│   ├── agents/
│   │   ├── risk_agent.py         # LangChain ReAct single-engine agent
│   │   └── tools/                # 4 agent tools (DB query, inference, SHAP, plan)
│   └── api/
│       ├── main.py               # FastAPI app + CORS + lifespan
│       ├── schemas.py            # Pydantic request/response models
│       └── routes/
│           ├── mas.py            # MAS bus + negotiation endpoints
│           ├── predict.py        # /predict
│           ├── agent.py          # /agent/intervene
│           └── assets.py         # /assets
├── dashboard/
│   ├── streamlit_app.py          # Main Streamlit UI
│   └── components/               # Risk gauge, SHAP chart, intervention panel
├── scripts/
│   ├── setup_data.py             # Data pipeline + DB seeding
│   ├── train_model.py            # Model training entry point
│   ├── run_mas_demo.py           # MAS negotiation demo (Rich terminal UI)
│   └── run_agent_demo.py         # Single-agent demo
├── tests/                        # pytest unit + integration tests
├── notebooks/                    # EDA, training experiments, SHAP analysis
├── config/config.yaml            # All hyperparameters and paths
├── Dockerfile
├── docker-compose.yml
└── Makefile
```

---

## ML Model: Mamba SSM Regressor

A **pure-PyTorch** implementation of the Mamba selective state space model — no CUDA kernels, fully portable across CPU and GPU.

### Architecture

```
Input (batch, window=30, features=17)
    │
    ▼
[MambaBlock × 4]
    ├── Depthwise Conv1d (local context)
    ├── SSMCore: discretised A/B/C with ZOH + input-dependent Δ
    ├── SiLU gating
    └── Residual connection
    │
    ▼
Mean pooling over time dimension
    │
    ▼
Regression head → predicted RUL (scalar)
```

```python
from src.models.mamba_model import MambaRegressor

model = MambaRegressor(n_features=17, d_model=64, d_state=16, n_layers=4)
# x: (batch, window=30, features=17)
rul = model(x)  # → (batch,) predicted remaining useful life in cycles
```

### Model Performance

Trained on synthetic NASA CMAPSS FD001 (200 training units, 100 test units):

| Metric | Value |
|---|---|
| **R²** | **0.9871** |
| **RMSE** | **1.63 cycles** |
| **MAE** | **1.34 cycles** |

Key design decisions that achieved near-perfect R²:
- Shared global baseline across all units (prevents memorisation of absolute sensor values)
- Fixed total life of 160 cycles (eliminates RUL ambiguity)
- Sigmoid degradation curve (SNR ~16–40× above noise)
- Unit-holdout validation (val set uses mid-life cutoff on held-out units)
- Test units generated at full 160 cycles then truncated (preserves degradation scale)

---

## Multi-Agent System: Negotiation Protocol

### Agent Lifecycle

Each `EngineAgent` executes this cycle autonomously:

```
1. SENSE   — reads own sensor history from local DB (private)
2. THINK   — runs Mamba SSM inference at the edge (private)
3. EXPLAIN — runs gradient-based SHAP, identifies top degradation drivers (private)
4. ARGUE   — composes natural language bid argument (local)
5. ACT     — submits bid metadata to BlackboardBus (public)
```

### Priority Scoring Formula

The Coordinator ranks engines using:

```
P = 0.35 × risk_score
  + 0.30 × (1 - predicted_rul / max_rul)
  + 0.20 × normalised_failure_cost
  + 0.15 × shap_urgency
```

Where:
- `risk_score` = 1 − (RUL / max_rul), clamped to [0, 1]
- `shap_urgency` = normalised mean of top-3 gradient importances
- `normalised_failure_cost` = engine failure cost / max fleet cost (in $k)

### Example Output

```
Engine Bids (Blackboard)
╭────────┬───────┬────────────┬──────────┬────────────────┬──────────────┬──────────────────╮
│ Engine │  RUL  │ Risk Score │  Level   │ Failure Cost$k │ SHAP Urgency │ Top Features     │
├────────┼───────┼────────────┼──────────┼────────────────┼──────────────┼──────────────────┤
│   3    │  3.2  │   0.9744   │ CRITICAL │      1400      │    0.8912    │ sensor_9, sen... │
│   1    │  8.1  │   0.9352   │ CRITICAL │      1836      │    0.7634    │ sensor_14, s...  │
│   5    │ 12.4  │   0.9008   │ CRITICAL │       800      │    0.6821    │ sensor_7, sen... │
╰────────┴───────┴────────────┴──────────┴────────────────┴──────────────┴──────────────────╯

Winner: Engine 3  |  Priority Score: 0.864212
Deferred: [1, 5, 2]
```

---

## API Endpoints

### Standard Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | System health + model/DB status |
| `GET` | `/assets` | List all registered assets |
| `GET` | `/assets/{unit_id}/history` | Sensor + prediction history |
| `POST` | `/predict` | Run Mamba model inference |
| `POST` | `/agent/intervene` | Full LangChain agent assessment + plan |

### MAS Bus Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/mas/bus/bid` | Engine agent submits bid (metadata only) |
| `GET` | `/mas/bus/bids` | Coordinator reads all bids |
| `POST` | `/mas/bus/decision` | Coordinator posts maintenance decision |
| `GET` | `/mas/bus/decision` | Any agent reads the decision |
| `GET` | `/mas/bus/status` | Bus health and state |
| `POST` | `/mas/bus/reset` | Start a new negotiation cycle |
| `POST` | `/mas/run` | Full fleet simulation — sense → infer → explain → bid → negotiate → decide |

Interactive docs: `http://localhost:8000/docs` (or `https://agentic-mamba-107202674086.us-central1.run.app/docs` for the live demo)

---

## Configuration

All hyperparameters in `config/config.yaml`:

```yaml
model:
  d_model: 64       # SSM hidden dimension
  d_state: 16       # State space dimension N
  n_layers: 4       # Stacked MambaBlocks

data:
  window_size: 30   # Sliding window length
  max_rul: 125      # RUL ceiling for normalisation

training:
  epochs: 20
  learning_rate: 0.001
  patience: 5       # Early stopping patience

agent:
  model_name: "gpt-4o"
  max_iterations: 6
```

---

## Docker

```bash
# Full stack (API + Dashboard + PostgreSQL)
make docker-up

# Or individually
docker-compose up postgres api
docker-compose up dashboard
```

---

## Deployment

The FastAPI backend runs on **Google Cloud Run** — fully managed, serverless, auto-scaling to zero when idle. The live demo linked at the top of this README points at the `agentic-mamba` Cloud Run service deployed in `us-central1` (Iowa).

### Why Cloud Run?

- **Auto-scales to zero** — zero cost while idle, fits comfortably in the Cloud Run free tier for demo traffic.
- **HTTPS by default** — no TLS config needed.
- **Cold start ~15 s** — the first request after a period of inactivity loads the PyTorch runtime; subsequent requests are sub-second.
- **Capped at 3 instances** — prevents runaway spend if the URL ever gets hammered.

### Try the live API

```bash
# Health check (should return 200 OK with model_loaded=true)
curl https://agentic-mamba-107202674086.us-central1.run.app/health

# Run a RUL prediction for engine #1
curl -X POST https://agentic-mamba-107202674086.us-central1.run.app/predict \
  -H 'Content-Type: application/json' \
  -d '{"unit_id": 1, "window_size": 30}'

# Run a full multi-agent negotiation cycle — the flagship demo
curl -X POST https://agentic-mamba-107202674086.us-central1.run.app/mas/run \
  -H 'Content-Type: application/json' \
  -d '{"cycle": 1, "n_workers": 4}'
```

Interactive Swagger UI: **`https://agentic-mamba-107202674086.us-central1.run.app/docs`**

### Deploying your own copy

See **[DEPLOYMENT.md](DEPLOYMENT.md)** for a full step-by-step walkthrough (first-time `gcloud` users start there). The short version:

```bash
chmod +x deploy.sh
./deploy.sh <YOUR_GCP_PROJECT_ID>
```

The script runs `gcloud builds submit` (remote build — no local Docker needed) and `gcloud run deploy` with sensible defaults (2 GiB RAM, 2 CPU, max 3 instances, scale-to-zero, public access).

### Cost & serverless caveats

- **Cost:** expected **$0/month** for a demo under the Cloud Run free tier (2 M req/month, 360k GB-sec RAM).
- **SQLite on Cloud Run:** `data/assets.db` is baked into the image. Writes from `/predict` (which persist prediction history) work on the instance's ephemeral disk but **do not survive** scale-to-zero or instance recycling. For persistent writes, migrate to Cloud SQL (Postgres) by setting the `DB_URL` env var.
- **Streamlit dashboard** is *not* deployed to Cloud Run in the default setup — it's designed to run locally against either localhost or the Cloud Run URL (set `API_BASE_URL`). A separate Cloud Run service for Streamlit is possible but out of scope for this portfolio demo.

---

## Research Context

This project implements and demonstrates several concepts relevant to **autonomous systems and multi-agent AI research**:

| Concept | Implementation |
|---|---|
| **Partial observability** | Raw sensor data never leaves the edge agent — only scalar metadata is broadcast |
| **Decentralised edge intelligence** | Each agent runs full inference + SHAP locally with no coordination during reasoning |
| **Blackboard architecture** | Shared bus where agents post and read without direct peer communication |
| **Argumentation-based negotiation** | Each agent generates a structured NL argument for its maintenance claim |
| **State space models (SSMs)** | Pure-PyTorch Mamba with discretised ZOH and input-dependent timescale Δ |
| **Explainability at the edge** | Gradient-based attribution (SHAP proxy) runs on-device before transmission |

---

## Requirements

- Python 3.11+
- PyTorch 2.1+ (CPU is fine; CUDA recommended)
- OpenAI API key — **only** needed for `--use-llm` mode; all core functionality works without it

Key packages: `torch`, `fastapi`, `langchain`, `streamlit`, `sqlalchemy`, `scikit-learn`, `shap`, `loguru`, `rich`, `typer`

---

## License

MIT License. See [LICENSE](LICENSE) for details.
