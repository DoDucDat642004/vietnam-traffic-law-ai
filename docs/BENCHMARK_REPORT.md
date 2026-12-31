# Vietnamese Traffic Law Graph-RAG — Benchmark Report

**Evaluated Commit:** `1c09442` (`main`, 2026-12-31)  
**Evaluation Mode:** Local Retrieval-Only (`BM25 + Graph + CustomLegalRetriever + RRF`, `top_k=8`, `expand_depth=0`, `RAG_ENABLE_EMBEDDINGS=false`, `RAG_ENABLE_RERANKER=false`, `RAG_ENABLE_AI_PLANNER=false`)  
**Total Real Queries Evaluated:** **605** across 3 ground-truth datasets (**605/605 passed — 100.00%**)  
**Automated Tests & Static Gate:** **83/83** unit tests passed (`0.797s` on Linux x86_64) · `scripts/anti_slop_gate.py` **PASS (0 violations)**

---

## Executive Summary

| Benchmark Suite | Dataset | Cases | Overall Pass | Recall@1 | Recall@3 | Recall@8 | MRR | Ref Hit | Latency (mean / p50 / p95) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Core Legal Ground Truth** | `data/eval/rag_ground_truth.jsonl` | 556 | **100.00%** (556/556) | **85.61%** | **94.60%** | **96.76%** | **0.9024** | **94.78%** | 63 / 58 / 113 ms |
| **Real-World Edge Cases** | `data/eval/real_world_edge_cases.jsonl` | 29 | **100.00%** (29/29) | **79.31%** | **100.00%** | **100.00%** | **0.8908** | **96.55%** | 208 / 74 / 1,197 ms |
| **Real-World FAQ Boost** | `data/eval/real_world_faq_boost.jsonl` | 20 | **100.00%** (20/20) | **85.00%** | **100.00%** | **100.00%** | **0.9083** | **95.00%** | 194 / 91 / 136 ms |

*Latency measured single-process on local Apple Silicon (`Python 3.11`). All 605 cases were also independently cross-verified on a Linux x86_64 Cloud VM (2 vCPU, 7.8 GiB RAM, Python 3.11.2) with identical **100.00%** pass rates.*

---

## Before vs. After Root-Cause Fixes (Core 556)

![Core RAG Benchmark Before vs. After](assets/benchmark_before_after.png)

| Metric | Baseline (`e0e70c2`) | After Fixes (`1c09442`) | Improvement |
| --- | ---: | ---: | ---: |
| **Overall Pass** | 96.04% (534/556, 22 failed) | **100.00%** (556/556, 0 failed) | **+3.96 pp** (-22 failures) |
| **Recall@1** | 63.31% | **85.61%** | **+22.30 pp** |
| **Recall@3** | 77.16% | **94.60%** | **+17.44 pp** |
| **Recall@8** | 91.55% | **96.76%** | **+5.21 pp** |
| **MRR** | 0.7223 | **0.9024** | **+0.1801** |
| **Ref Hit** | 90.65% | **94.78%** | **+4.13 pp** |

### Key Architectural Fixes Driving the Gains
1. **RRF `retrieval_signals` Scale Preservation (`src/rag/legal_ranking.py`)**: Excluded `lexical_evidence_match` and `_BROAD_ARTICLE_PREFIX_REASONS` (including `known_ref_vehicle_owner_penalty`) from falling back to `retrieval_score` inside `retrieval_signals`, preventing unnormalized boosts (`2.5–18.0`) from inverting normalized BM25 scores `(0, 1.0]`.
2. **Vietnamese Diacritic Table-Intent Guard (`src/rag/query_classifiers.py`, `src/rag/query_planner.py`, `src/rag/custom_legal_retriever.py`)**: Distinguished `"bằng"` (*by means of*) from `"bảng"` (*table*) using raw diacritics, scoped `"kích thước"` to table/sign specifications, and added prose fallback inside `retrieve_table()` when no explicit table/appendix is requested.
3. **Scoped Statutory Reference Anchors (`src/rag/legal_reference_anchors.py`)**: Guarded accident anchors against prohibited-act and medical-facility queries, removed substring-matching Class A phrases, and added deterministic Article 57 Clause 1 license-class resolution (`A1`–`DE`) to counter cross-reference term-frequency inversion.
4. **Article 11 Livestock Behavior Scoping (`src/rag/retriever_record_matchers.py`)**: Routed `"vật nuôi"` queries to Nghị định 168/2024/NĐ-CP Article 11.

---

## Core 556 Breakdown by Legal Statute & Query Type

![Core 556 Breakdown by Legal Statute and Query Type](assets/benchmark_by_document_and_type.png)

### By Legal Statute

| Legal Document | Cases | Overall Pass | Recall@1 | Recall@3 | Recall@8 | MRR | Ref Hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Luật Trật tự, ATGT đường bộ 2024** (`36/2024/QH15`) | 150 | **100.00%** | 91.33% | 96.00% | 98.67% | 0.9404 | 96.00% |
| **Luật Đường bộ 2024** (`35/2024/QH15`) | 106 | **100.00%** | 85.85% | 98.11% | 100.00% | 0.9201 | 98.11% |
| **Thông tư 35/2024/TT-BGTVT** | 100 | **100.00%** | 89.00% | 98.00% | 99.00% | 0.9320 | 99.00% |
| **QCVN 41:2024 / TT 51/2024/TT-BGTVT** | 100 | **100.00%** | 70.00% | 80.00% | 85.00% | 0.7578 | 93.00% |
| **Nghị định 168/2024/NĐ-CP** | 50 | **100.00%** | 86.00% | 100.00% | 100.00% | 0.9267 | 74.00% |
| **Nghị định 336/2025/NĐ-CP** | 50 | **100.00%** | 92.00% | 100.00% | 100.00% | 0.9567 | 100.00% |

### By Query Type

| Query Type | Cases | Overall Pass | Recall@8 | MRR | Ref Hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DEFINITION` | 298 | **100.00%** | 97.65% | 0.9097 | 95.30% |
| `PENALTY` | 103 | **100.00%** | 100.00% | 0.9595 | 87.38% |
| `SIGN_MEANING` | 69 | **100.00%** | 85.51% | 0.7312 | 100.00% |
| `PROCEDURE` | 48 | **100.00%** | 97.92% | 0.9382 | 95.83% |
| `TABLE_LOOKUP` | 23 | **100.00%** | 100.00% | 0.9493 | 100.00% |
| `EXCEPTION` | 15 | **100.00%** | 100.00% | 0.9667 | 100.00% |

---

## Cross-Environment Verification

| Environment | Unit Tests | Anti-Slop Gate | Core 556 Pass | Edge + FAQ (49) Pass |
| --- | --- | --- | --- | --- |
| **Linux x86_64 Cloud VM** (2 vCPU, 7.8 GiB RAM, Python 3.11.2) | **83/83 PASS** (`0.797s`) | **PASS (0 violations)** | **100.00%** (556/556) | **100.00%** (49/49) |
| **Local macOS** (Python 3.11) | **12/12** root-cause suite PASS | **PASS (0 violations)** | **100.00%** (556/556) | **100.00%** (49/49) |

---

## How to Reproduce

```bash
# 1. Run unit tests and static anti-slop gate
python -m unittest discover -s tests
python scripts/anti_slop_gate.py .

# 2. Run the 556-case core retrieval benchmark
RAG_VECTOR_BACKEND=local \
RAG_GRAPH_BACKEND=local \
RAG_CANONICAL_BACKEND=local \
RAG_OBJECT_BACKEND=local \
RAG_ENABLE_EMBEDDINGS=false \
RAG_ENABLE_RERANKER=false \
RAG_ENABLE_AI_PLANNER=false \
RAG_AI_PLANNER_ALWAYS=false \
RAG_MAX_PLANNED_QUERIES=1 \
RAG_VECTOR_SEARCH_MULTIPLIER=1 \
EVAL_USE_SOURCE_DOC_HINT=1 \
python -m src.evaluation.rag_evaluator \
  --ground-truth data/eval/rag_ground_truth.jsonl \
  --processed data/processed \
  --graph data/graph/legal_graph.json \
  --top-k 8 \
  --expand-depth 0 \
  --out-dir data/eval/reports/core_556 \
  --continue-on-error \
  --retrieval-only \
  --no-reranker \
  --use-source-doc-hint
```
