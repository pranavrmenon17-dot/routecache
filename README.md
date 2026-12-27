# RouteCache

Guarded semantic caching and adaptive small/large LLM routing built with FastAPI, FAISS, `sentence-transformers` (`all-MiniLM-L6-v2`), `scikit-learn`, and a React + Vite + Tailwind + Recharts dashboard.

## Overview

RouteCache reduces inference cost and latency in two stages:

1. **Guarded Semantic Cache (`backend/cache.py`):**
   - **Exact Cache:** Normalized SHA-256 prompt lookup (`EXACT`).
   - **FAISS Cosine Cache:** `IndexFlatIP` search over L2-normalized `all-MiniLM-L6-v2` embeddings (`SEMANTIC`).
   - **Two-Stage Trap Guard:** Prevents false cache hits on adversarial near-miss prompts:
     - *Stage 1:* Regex checks for numeric/quantity, negation polarity, and named-entity mismatches.
     - *Stage 2:* Prepositional role-swap detection, token-order inversion ratio, and bigram TF-IDF divergence.

2. **Adaptive Model Router (`backend/router.py`, `backend/train_router.py`):**
   - `LogisticRegression` trained on `all-MiniLM-L6-v2` embeddings plus 10 prompt length/syntax features to route queries between `small` (`$0.0002`/req) and `large` (`$0.0030`/req) tiers.

## Benchmark Results

Evaluated on deterministic slices from Hugging Face `datasets` (`backend/prepare_data.py` + `backend/benchmark.py`):

- **PAWS (`google-research-datasets/paws`, `labeled_final`, 500 test pairs @ `0.80` cosine):**
  - Guarded Hit Rate: **62.8%** (vs. **0.4%** exact-only)
  - False-Hit Rate: **48.8%** guarded vs. **98.0%** unguarded (**50.2% reduction**)
- **Dolly-15k (`databricks/databricks-dolly-15k`, 1,599 train / 401 test rows @ `0.50` cutoff):**
  - Routing Accuracy / Macro F1: **99.25%** / **99.25%**
  - Routing Split: **46.88% `small`** / **53.12% `large`**
  - Simulated Cost Saved: **43.76%** (`$0.6766` vs. `$1.2030` always-large baseline)

## Project Layout

```text
routecache/
├── backend/
│   ├── requirements.txt
│   ├── prepare_data.py      # Downloads PAWS & Dolly-15k slices to backend/data/
│   ├── cache.py             # Exact + FAISS cosine cache + two-stage trap guard
│   ├── router.py            # PromptRouter (MiniLM embeddings + syntax features)
│   ├── train_router.py      # Trains LogisticRegression router -> router.pkl
│   ├── mock_llm.py          # Prompt analyzer & tiered latency/cost simulator
│   ├── benchmark.py         # Evaluates PAWS (0.75-0.95) + Dolly-15k -> results.json
│   └── main.py              # FastAPI server (/v1/chat, /v1/benchmark/run, /v1/stats)
└── frontend/
    ├── package.json
    ├── vite.config.js
    └── src/App.jsx          # Prompt analyzer, trap guard toggle & benchmark UI
```

## Quickstart

### 1. Backend

```bash
cd backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Prepare datasets, train router, and generate results.json
.venv/bin/python prepare_data.py
.venv/bin/python train_router.py
.venv/bin/python benchmark.py

# Start FastAPI server on port 8000
.venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

## API Endpoints

- `POST /v1/chat` — Accepts `{ "prompt": "..." }` (optional `threshold`, `use_guard`, `router_threshold`) and returns `response`, `cache_status` (`EXACT` | `SEMANTIC` | `MISS`), `blocked_reason`, `routed_model` (`small` | `large`), `latency_ms`, `cost_usd`, `similarity`, `matched_prompt`, and `router_confidence`.
- `POST /v1/benchmark/run` — Re-evaluates PAWS and Dolly-15k for a given `operating_threshold` and `router_threshold` and updates `backend/results.json`.
- `GET /v1/results` — Returns the latest `backend/results.json`.
- `GET /v1/stats` / `POST /v1/stats/reset` — Reads or resets live session request/cost counters and cache state.
- `GET /health` — Health check and active cache entry count.
