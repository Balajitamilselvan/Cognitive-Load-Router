# Cognitive Load Router (CLR)

> **Intelligent Query Routing System for Multi-Tier Local LLM Inference**

Automatically routes queries to **Rules → Small LLM → Big LLM** based on predicted cognitive complexity, cost, latency, and past failures.

## 🏗️ Architecture

```
                ┌────────────────────┐
User Query ───▶ │  Query Analyzer     │
                └─────────┬──────────┘
                          │
                ┌─────────▼──────────┐
                │ Difficulty Model   │
                └─────────┬──────────┘
                          │
                ┌─────────▼──────────┐
                │ Routing Engine     │
                └───┬────────┬───────┘
                    │        │
        ┌───────────▼─┐   ┌──▼────────────┐
        │ Rule Engine │   │ Small LLM     │
        └───────────┬─┘   └──┬────────────┘
                    │        │
                 ┌──▼────────▼──┐
                 │ Big LLM       │
                 └──────┬────────┘
                        │
                ┌───────▼────────┐
                │ Answer Evaluator│
                └───────┬────────┘
                        │
                ┌───────▼────────┐
                │ Learning Engine│
                └───────┬────────┘
                        │
                ┌───────▼────────┐
                │ Metrics Store  │
                └───────┬────────┘
                        │
                 Dashboard / API
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- Ollama with Llama models

### 1. Clone and Setup

```bash
cd clr
cp .env.example .env
```

### 2. Start Infrastructure

```bash
docker-compose up -d
```

### 3. Install Ollama

**Windows:**
```powershell
# Download from https://ollama.ai/download
# Or use winget:
winget install Ollama.Ollama
```

**Pull Models:**
```bash
ollama pull llama3:8b-instruct
ollama pull llama3:70b  # Optional: for big model tier
```

### 4. Install Python Dependencies

```bash
python -m venv venv
.\venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 5. Run the Server

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 6. Launch Dashboard

```bash
streamlit run dashboard/app.py
```

## 📁 Project Structure

```
clr/
├── backend/
│   ├── main.py                # FastAPI entry
│   ├── router/
│   │   ├── analyzer.py        # Feature extraction
│   │   ├── difficulty.py      # Classifier
│   │   ├── routing.py         # Routing policy
│   │   ├── evaluator.py       # Answer scoring
│   │   └── learner.py         # Auto-learning loop
│   ├── engines/
│   │   ├── rule_engine.py
│   │   ├── small_llm.py
│   │   └── big_llm.py
│   ├── db/
│   │   ├── models.py
│   │   └── crud.py
│   └── metrics/
│       └── cost_latency.py
│
├── training/
│   ├── build_dataset.py
│   ├── train_difficulty.py
│   └── retrain_router.py
│
├── dashboard/
│   └── app.py
│
├── models/
│   ├── difficulty_model.pkl
│   └── embeddings_cache/
│
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## 🔧 Configuration

Edit `.env` to configure:

| Variable | Description | Default |
|----------|-------------|---------|
| `OLLAMA_BASE_URL` | Ollama API endpoint | `http://localhost:11434` |
| `SMALL_MODEL` | Model for simple queries | `llama3:8b-instruct` |
| `BIG_MODEL` | Model for complex queries | `llama3:70b` |
| `ESCALATION_THRESHOLD` | Quality score to trigger escalation | `0.6` |

## 📊 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/query` | Submit a query for routing |
| `GET` | `/query/{id}` | Get query details |
| `GET` | `/metrics` | System metrics summary |
| `GET` | `/health` | Health check |
| `POST` | `/feedback` | Submit quality feedback |

## 🧠 How Routing Works

1. **Query Analysis**: Extract features (length, complexity, domain)
2. **Difficulty Prediction**: ML classifier predicts tier
3. **Routing Decision**: Apply policy with confidence thresholds
4. **Execution**: Run through selected tier
5. **Evaluation**: Score response quality
6. **Learning**: Update model with outcomes

## 📈 Tier Comparison

| Tier | Latency | Cost | Use Case |
|------|---------|------|----------|
| **Rule** | <10ms | Free | Greetings, math, conversions |
| **Small LLM** | <2s | Low | General Q&A, summaries |
| **Big LLM** | <10s | High | Complex reasoning, coding |

## 🔄 Auto-Learning

The system automatically:
- Tracks success/failure rates per tier
- Adjusts routing thresholds based on outcomes
- Generates training samples from production data
- Retrains the classifier on schedule

## 📜 License

MIT License
