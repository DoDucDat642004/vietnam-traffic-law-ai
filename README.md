---
title: LuatGiaoThongDuongBoAI
emoji: "🚦"
colorFrom: green
colorTo: blue
sdk: docker
pinned: false
---

# Vietnamese Traffic Law Graph-RAG (`vietnam-traffic-law-ai`)

[![CI](https://github.com/DoDucDat642004/vietnam-traffic-law-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/DoDucDat642004/vietnam-traffic-law-ai/actions/workflows/ci.yml) [![Hugging Face Space](https://img.shields.io/badge/Hugging%20Face%20Space-LuatGiaoThongDuongBoAI-blue)](https://huggingface.co/spaces/doducdat642004/LuatGiaoThongDuongBoAI)

Vietnamese Traffic Law AI (`Legal-QA-Traffic-Laws` / `vietnam-traffic-law-ai`) is a domain-specific RAG system for looking up Vietnamese road traffic law. It combines a Streamlit UI, FastAPI backend, Qdrant vector retrieval, OpenVINO-accelerated `bkai-foundation-models/vietnamese-bi-encoder` embeddings, graph expansion, table/sign evidence, and optional Gemini synthesis.

The system is built for practical legal QA: vague questions, traffic-sign questions, penalty lookup, article-level detail, table/image evidence, multi-law reasoning, and out-of-scope detection.

## Live Demo

Try the deployed application on Hugging Face Spaces: **[LuatGiaoThongDuongBoAI](https://huggingface.co/spaces/doducdat642004/LuatGiaoThongDuongBoAI)**.

Explore Vietnamese traffic-law questions, article references, and traffic-sign lookup directly in the browser without setting up the project locally.

## Main Capabilities

- Text QA for Vietnamese road traffic law with article/clause/point references.
- Query planning and sequential retrieval for complex real-world situations.
- Graph expansion across related legal articles, clauses, traffic signs, tables, and source images.
- Traffic-sign lookup and image-based sign recognition.
- Deterministic fallbacks for key cases when the LLM is unavailable: P.127, speed violations, broad penalty questions, max/min fines, max point deduction, and out-of-scope questions.
- Automatic answer trace, claim verification, source search, graph trace, and data status panels in the frontend.
- Qdrant-backed semantic retrieval using the exported OpenVINO vietnamese-bi-encoder model under `data/models/openvino/bkai-foundation-models_vietnamese-bi-encoder`.

## Legal Data Included

The prepared dataset currently covers:

- Nghị định 168/2024/NĐ-CP
- Nghị định 336/2025/NĐ-CP
- Luật Đường bộ 2024
- Luật Trật tự, an toàn giao thông đường bộ 2024
- QCVN 41:2024 / Thông tư 51/2024/TT-BGTVT
- Thông tư 35/2024/TT-BGTVT
- Curated handmade QA and sign/table records under `data/processed/handmade`

Large data assets under `data/processed` and `data/graph/legal_graph.json` are tracked with Git LFS. Install Git LFS before cloning if you need the full dataset locally.

## Architecture

```text
Streamlit UI
    |
FastAPI API
    |
LegalGraphRAG
    |-- Query planner and adaptive analyzer
    |-- Sequential retrieval orchestrator
    |-- Qdrant vector store
    |-- OpenVINO vietnamese-bi-encoder embedder
    |-- Local graph JSON or Neo4j
    |-- Table/sign/image retrievers
    |-- Gemini model fallback policy
```

## Requirements

- Python 3.10 or newer
- 8 GB RAM minimum for local Qdrant/OpenVINO retrieval
- Git LFS for full data checkout
- Qdrant service on `QDRANT_URL` for the default runtime
- Optional: Docker, Neo4j, PostgreSQL, MinIO for local full-stack runs

## Local Setup

Use Python 3.11 in a fresh virtual environment. The OpenVINO backend now uses Optimum Intel 2.4 and Transformers 5. Keep existing model directories separate from any new exports. On Linux x86_64, install the CPU pair from the Dockerfile before the requirements if you want a CPU-only installation.

After pulling the model files with Git LFS and installing dependencies, run the offline model check from the repository root. It loads both local OpenVINO models, verifies the 768-dimensional output and compares two short passages. It does not need Gemini or Qdrant.

~~~bash
python -m scripts.check_openvino_retrieval
~~~

```bash
git clone https://github.com/DoDucDat642004/vietnam-traffic-law-ai.git
cd vietnam-traffic-law-ai
git lfs pull

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
```

Edit `.env` and set at least `GEMINI_API_KEY` if you want LLM-generated answers and image sign recognition. Without a Gemini key, the system still serves deterministic/extractive answers for many routes.

Start Qdrant before running the API:

```bash
docker compose -f docker-compose.rag.yml up -d qdrant
```

Default runtime settings are:

```env
RAG_VECTOR_BACKEND=qdrant
RAG_GRAPH_BACKEND=local
RAG_ENABLE_EMBEDDINGS=true
RAG_EMBEDDING_MODEL=bkai-foundation-models/vietnamese-bi-encoder
RAG_EMBEDDING_BACKEND=openvino
RAG_EMBEDDING_DIMENSION=768
RAG_EMBEDDING_MAX_LENGTH=256
RAG_OPENVINO_MODEL_DIR=data/models/openvino/bkai-foundation-models_vietnamese-bi-encoder
RAG_STRICT_VECTOR_BACKEND=true
RAG_ENABLE_RERANKER=false
RAG_ENABLE_RERANKER_FOR_HARD=true
RAG_MODEL_RERANK_LIMIT=8
RAG_PROFILE=balanced
RAG_MAX_PLANNED_QUERIES=8
RAG_RETRIEVAL_MAX_ROUNDS=3
RAG_RETRIEVAL_MAX_SLOTS=18
RAG_VECTOR_SEARCH_MULTIPLIER=3
RAG_GRAPH_MAX_EXPANDED_NODES=400
RAG_CHAT_TEXT_DEADLINE_SECONDS=360
CHAT_REQUEST_TIMEOUT_SECONDS=420
RAG_OVERVIEW_SUPPORT_MAX=64
RAG_LEGAL_DETAIL_SUPPORT_MAX=40
RAG_AGGREGATION_SUPPORT_MAX=56
RAG_INCLUDE_ANSWER_TRACE=true
RAG_AUTO_VERIFY_CLAIMS=true
QDRANT_COLLECTION=legal_traffic_records_vi
RAG_ANSWER_MODEL=gemini-3.1-flash-lite,gemini-2.5-flash-lite
RAG_VISION_MODEL=gemini-3.1-flash-lite,gemini-2.5-flash-lite
RAG_PLANNER_MODEL=gemini-3.1-flash-lite,gemini-2.5-flash-lite
RAG_CONDENSE_MODEL=gemini-3.1-flash-lite,gemini-2.5-flash-lite
RAG_SIGN_PROBE_MODEL=gemini-3.1-flash-lite,gemini-2.5-flash-lite
```

Start the API in the terminal where you activated the virtual environment. Leave it running.

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8002 --reload
```

In a second terminal, open the same repository root and activate the environment again. Wait for the health check to succeed before starting Streamlit.

```bash
source .venv/bin/activate
curl -fsS http://127.0.0.1:8002/health
TRAFFIC_LAW_API_URL=http://127.0.0.1:8002 streamlit run frontend/app.py --server.port 7860
```

Open [the local app](http://localhost:7860). To try a lookup, ask **“Biển báo P.102 có ý nghĩa gì?”** and compare the answer with the sign reference. The [hosted demo](https://huggingface.co/spaces/doducdat642004/LuatGiaoThongDuongBoAI) may take time to start after inactivity.

For an Intel Core i9 / 16 GB RAM machine, keep `RAG_PROFILE=balanced`, OpenVINO embeddings, `RAG_ENABLE_RERANKER=false`, and `RAG_ENABLE_RERANKER_FOR_HARD=true` for interactive use. Easy questions stay fast with lexical/graph ranking; hard questions lazy-load the OpenVINO reranker and rerank a small candidate pool.

## Docker

```bash
docker build -t traffic-law-ai .
# Optional offline regression, OpenVINO and service health checks
bash scripts/check_docker_image.sh traffic-law-ai
docker run --rm -p 7860:7860 --env-file .env traffic-law-ai
```

The container starts FastAPI on port `8002` internally and Streamlit on port `7860`. Provide a reachable `QDRANT_URL` when running the Docker image.

## Hugging Face Spaces Deployment

The project is deployed at [huggingface.co/spaces/doducdat642004/LuatGiaoThongDuongBoAI](https://huggingface.co/spaces/doducdat642004/LuatGiaoThongDuongBoAI) using the Docker SDK.

To deploy your own instance:

1. Create a new Space with SDK `Docker`.
2. Push the repository, including Git LFS files.
3. Add secrets in **Settings > Secrets**:
   - `GEMINI_API_KEY`
   - `QDRANT_URL` and optional `QDRANT_API_KEY`
4. Use `.env.huggingface.example` as the Space variable template. It keeps the serving path on Qdrant + OpenVINO with 768-dimension vectors and enables AI planner, lexical hybrid search, and reranker.

The OpenVINO model is expected at `data/models/openvino/bkai-foundation-models_vietnamese-bi-encoder`. Set `RAG_OPENVINO_EXPORT=true` only when you intentionally want to export/download a missing model. PostgreSQL is not required for online answering; it is only used by the sync pipeline for canonical record storage.

## Full-Stack Backends

Start local infrastructure:

```bash
docker compose -f docker-compose.rag.yml up -d postgres qdrant neo4j minio
cp .env.rag.example .env
```

Then sync stores:

```bash
python -m src.data_pipeline.rag_store_sync
```

Qdrant is the default vector store. Neo4j, PostgreSQL, and MinIO remain optional for graph persistence, canonical records, and asset storage.

## Rebuild Rules

Rebuild Qdrant whenever `RAG_EMBEDDING_MODEL`, `RAG_EMBEDDING_BACKEND`, `RAG_EMBEDDING_DIMENSION`, or `QDRANT_EMBED_TEXT_MAX_CHARS` changes:

```bash
RAG_VECTOR_BACKEND=qdrant \
RAG_EMBEDDING_BACKEND=openvino \
RAG_EMBEDDING_MODEL=bkai-foundation-models/vietnamese-bi-encoder \
RAG_EMBEDDING_DIMENSION=768 \
RAG_EMBEDDING_MAX_LENGTH=256 \
python -m src.data_pipeline.rag_store_sync --skip-postgres --skip-neo4j --skip-minio
```

The Qdrant store validates the collection vector size and embedding metadata on startup. A stale collection is recreated automatically. The graph does not depend on embedding vectors; rebuild or resync graph only when `data/processed` or graph export logic changes.

## Useful API Endpoints

- `GET /health`
- `GET /system/status`
- `GET /sources/search`
- `GET /graph/trace`
- `POST /chat/analyze`
- `POST /chat/text`
- `POST /chat/sign`
- `POST /chat/table`
- `POST /chat/image`
- `POST /chat/verify`

## Benchmarks

Evaluated across **all 683 real Vietnamese traffic-law queries** (`5` datasets, `top_k=8`, `expand_depth=1`) in both **Local (`BM25 + Graph`)** and **Production (`Qdrant + OpenVINO 768-dim vietnamese-bi-encoder + Graph`)** modes with **100.00% retrieval & adaptive completion pass (683/683)**, zero-LLM extractive answer scoring (`LegalAnswerRenderer`), and **84/84** passing unit tests (`0` anti-slop violations). Full breakdown, `expand_depth=0 vs 1` ablation, OpenVINO CPU throughput, and reproduction commands: **[docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)**.

| Suite | Cases | Local Pass (`BM25+Graph`) | Prod Pass (`Qdrant+OV 768d`) | Local R@1 | **Prod R@1** | Local MRR | **Prod MRR** | Extractive Answer Pass (`Qdrant+OV`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Core Ground Truth** (`rag_ground_truth.jsonl`) | 556 | **100.00%** | **100.00%** | 85.61% | **86.15%** | 0.9024 | **0.9046** | **72.50%** (`40` stratified; `95.0%` claim support) |
| **6 JSON Statute Boosts** (`*_boost.json`) | 36 | **100.00%** | **100.00%** | **83.33%** | **83.33%** | **0.8889** | **0.8889** | **80.56%** (`94.8%` num, `98.6%` claim) |
| **Real-World Edge Cases** (`real_world_edge_cases.jsonl`) | 29 | **100.00%** | **100.00%** | **79.31%** | **79.31%** | **0.8908** | **0.8908** | **89.66%** (`100%` num, `100%` claim) |
| **Real-World FAQ Boost** (`real_world_faq_boost.jsonl`) | 20 | **100.00%** | **100.00%** | 85.00% | **90.00%** | 0.9083 | **0.9375** | **90.00%** (`95.0%` cit, `100%` claim) |
| **Deep Probe Multi-Slot** (`deep_probe_questions_20260521.jsonl`) | 42 | **100.00%** | **100.00%** | **100% doc/sign** | **100% doc/sign** | — | — | **100.00%** completion (`13/13` signs) |

![Full 683-Query Retrieval & Extractive Answer Benchmark](docs/assets/benchmark_full_suites_comparison.png)

## Validation

Run the automated 84-test regression suite (covering `QdrantLegalVectorStore` multi-clone hybrid RRF fusion, `LegalContextAssembler`, RRF reranking, Vietnamese table/anchor scoping, extractive decimal VND fine calculation, UTF-8 JSON caches, and FastAPI upload/CORS guards):

```bash
pytest tests -q
```

Syntax check:

```bash
find api frontend scripts src -name '*.py' -print0 | xargs -0 python -m py_compile
bash -n entrypoint.sh
find scripts -name '*.sh' -print0 | xargs -0 bash -n
```

Configuration sanity check:

```bash
python - <<'PY'
from src.rag.rag_store_config import RAGStoreConfig

config = RAGStoreConfig()
print(config.vector_backend)
print(config.embedding_backend)
print(config.embedding_model)
print(config.openvino_model_dir)
PY
```

## Repository Hygiene

- Do not commit `.env`, local caches, `.venv`, or generated reports.
- Large legal assets are managed through Git LFS.
- `data/vector_db` is generated locally and intentionally not required for a fresh local build.
- Keep README, `.env.example`, and `requirements.txt` updated whenever runtime behavior changes.

## Disclaimer

This project supports legal research and traffic-law lookup. It is not a substitute for official legal advice or the original legal documents. For administrative or enforcement decisions, verify against official promulgated texts and competent authorities.
