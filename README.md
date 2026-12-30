# Search Ad Learning

**Visualization demo of how search engines determine ad topics and audience segments.**

Interactive search UI that evolves into a word cloud and audience-segment view,
backed by a Python machine-learning taxonomy service.

![Search bar, word cloud, audience segments and query history after five searches](docs/app.png)

This project demonstrates:
- Online learning with user feedback loops
- Per-user state isolation with shared global knowledge
- Full-stack ML system design (UI → API → model → persistence)
- Cloud-ready architecture (Azure target)

---

# System Overview

Search Ad Learning simulates how search intent signals evolve into audience segments and ad targeting signals.

High-level flow:

1. User submits a search query
2. Backend predicts category probabilities
3. UI updates segment view + word cloud
4. User provides feedback or conversion signals
5. Model updates incrementally (online learning)
6. State persists per-user while global signals accumulate

The system supports both:
- Backend ML mode (FastAPI + SQLite locally, PostgreSQL when `DATABASE_URL` is set)
- Local fallback learning (browser-only simulation)

---

# Architecture

## Frontend
Located in `frontend/`:

- `index.html`
- `styles.css`
- `app.js`

Responsibilities:
- Query submission
- Visualization (word cloud + segment bars)
- Feedback collection
- Conversion click simulation
- Local fallback learning

The frontend finds its backend from the `backend-url` meta tag, or `http://127.0.0.1:8001`
on a local page. On local pages only, `?backendUrl=...` overrides it and is remembered.

If the backend fails, searches and feedback are learned in the page instead, and the
backend is tried again after 10 seconds. What the page learns this way is lost on reload.

## Backend (FastAPI)
Located in `backend/`:

- `main.py` – API routes
- `model_service.py` – Embedding-based classifier with online updates (see [Model Design](#model-design))
- `taxonomy_data.py` – Taxonomy definitions, seed corpus and tag expansion
- `store.py` – Persistence layer (SQLAlchemy)
- `audit_db.py` – SQLite-only audit: compares one user's predictions with their feedback and a lexical baseline (`python -m backend.audit_db`, user from `AUDIT_USER_ID`)

API endpoints:
- `GET /health`
- `GET /taxonomy`
- `GET /history`
- `GET /embedding`
- `POST /search` with `{ "query": "..." }`
- `POST /feedback` with `{ "query": "...", "category": "...", "confidence": 1.0 }`
- `POST /retrain` (requires a verified Bearer JWT; `X-User-Id` is not accepted because it rewrites the shared global model)
- `POST /history/clear`
- `POST /conversion/click`

---

# Data Model & State Isolation

## Global Tables
Shared across all users:
- `global_feedback_events`
- `global_conversion_affinity`
- `global_model_registry` (created by `store.py`, not yet written to)

## Per-User Tables
Isolated by `user_id`:
- `user_search_events`
- `user_feedback_events`
- `user_category_totals`
- `user_tag_totals`
- `user_embedding`
- `user_conversion_affinity`

`POST /history/clear` only deletes `user_*` rows for the active user and does not touch global tables.

This separation simulates multi-tenant ad-learning systems.

---

# Model Design

The backend classifier uses:
- Sentence embeddings from `all-MiniLM-L6-v2` (sentence-transformers, 384 dimensions)
- A scikit-learn `MLPClassifier` (hidden layers 192 → 64, ReLU, Adam) on top of those embeddings
- Incremental `partial_fit` updates from feedback and confident predictions
- Confidence weighting for corrections
- Per-category prototype vectors (mean seed embedding) that turn a user's
  running embedding into segment affinities

Learning sources:
- Initial taxonomy seed corpus
- Query embeddings
- Explicit user feedback
- Conversion click events, which re-rank the categories rather than train the classifier

Segment scores halve about every 9 days (`SEGMENT_DECAY_LAMBDA`, 0.08 per day), so old
interests fade.

This allows the model to evolve without full retraining cycles.

The trained model is saved to `backend/artifacts/taxonomy_model.joblib`. If the
file is missing, unreadable, or was built with a different embedding model, the
service retrains from the seed corpus on startup. The first start downloads the embedding model
from Hugging Face.

---

# Cloud Deployment Target

Azure deployment with `azd` (`azure.yaml`, `infra/`):

- Frontend: Azure Static Web Apps
- Backend: Azure Container Apps
- Database: Azure Database for PostgreSQL Flexible Server
- Secrets: Container App secrets (`DATABASE_URL`, `AUTH_JWT_SECRET`)
- Auth: HS256 Bearer JWTs signed with `AUTH_JWT_SECRET`

The Bicep templates also provision a Key Vault and a Storage account with a
`model-artifacts` blob container, but the backend does not use them yet: the
model file lives on the container's local disk, so a new revision retrains from
the seed corpus. Entra ID / B2C tokens (RS256, validated against JWKS) are not
supported yet.

The frontend has no sign-in and identifies itself with an `X-User-Id` header, which any
client can set to any value. For anything beyond a demo, issue JWTs and set
`REQUIRE_AUTH_TOKEN=1` on the backend, which then rejects the header. The bundled frontend
cannot send tokens yet, so with that setting its searches stay in the page.

## Backend container build (local)

```bash
docker build -t search-ad-learning-backend:latest backend
docker run --rm -p 8001:8001 \
  -e DATABASE_URL="postgresql+psycopg://<user>:<password>@<host>:5432/<db>" \
  search-ad-learning-backend:latest
```

---

# CI/CD

GitHub Actions workflows:
- `backend-ci.yml` – runs `pytest backend/tests` on pushes and pull requests to `main`
- `azure-deploy.yml` – provisions and deploys with `azd` on pushes to `main`
- `devskim.yml` – DevSkim security scan

Future improvements:
- Lint step
- Enforce test coverage thresholds
- Add model regression evaluation step
- Add dependency audit (bandit / pip-audit)

---

# Testing & Evaluation Roadmap

Current tests (`backend/tests/`) cover the model service (with the embedding
model stubbed), the taxonomy data, segment decay, history and user identity.

Planned improvements:

## Software Testing
- API integration tests
- Persistence layer tests on PostgreSQL
- Failure case tests (invalid input, offline backend)

## Model Evaluation
- Offline validation dataset
- Accuracy / F1 tracking
- Confusion matrix export
- Drift tracking across retrain cycles

## RAG-Style Extension (Future)
- Retrieval quality metrics
- Signal weighting analysis
- Conversion lift tracking

---

# Security Considerations

- JWT verification support
- Per-user isolation (enforced only with `REQUIRE_AUTH_TOKEN=1`)
- No secrets in frontend
- Secrets passed as Container App secrets, not baked into the image
- Clear separation between local fallback and production mode

Future improvements:
- Rate limiting
- Feedback poisoning detection
- Structured audit logging

---

# Running Locally

## Backend

Requires Python 3.10 or newer (CI and the Docker image use 3.11). On macOS the
system `python3` is 3.9, so name a newer interpreter explicitly.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
# Optional: without DATABASE_URL the backend uses SQLite at backend/runtime/events.db
export DATABASE_URL="postgresql+psycopg://<user>:<password>@<host>:5432/<db>"
# ENABLE_DEV_CORS=1 lets the page on localhost:8000 call the backend.
# Without it the backend rejects every cross-origin request.
ENABLE_DEV_CORS=1 uvicorn backend.main:app --host 127.0.0.1 --port 8001 --reload
```

## Frontend

```bash
python3 -m http.server 8000 --directory frontend
```

Open:

http://localhost:8000

---

# Why This Project Exists

This project explores:
- Online ML in interactive systems
- Feedback-driven model updates
- Multi-tenant ML state isolation
- Bridging frontend UX with ML pipelines

It is intentionally designed as a clean, non-technical entry point into applied ML system design.

---

# License

[MIT](LICENSE)
