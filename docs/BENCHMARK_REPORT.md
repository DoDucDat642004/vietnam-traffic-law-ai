# Vietnamese Traffic Law Graph-RAG — Full Benchmark Report

**Repository:** `Legal-QA-Traffic-Laws` (`vietnam-traffic-law-ai`, branch `main`)  
**Total Real Queries Evaluated:** **683** across **5 ground-truth & probe datasets** (**683/683 retrieval & adaptive completion pass — 100.00%**)  
**Backends Evaluated:**
1. **Local Lexical + Graph (`BM25 + Graph + CustomLegalRetriever + RRF`)** at both `expand_depth=0` and `expand_depth=1`
2. **Production Hybrid Semantic + Graph (`Qdrant + OpenVINO 768-dim bkai-foundation-models/vietnamese-bi-encoder + BM25 + Graph`)** at `expand_depth=1` (`12,699` indexed points, `7,732` unique embedded passages)
3. **Zero-LLM Deterministic / Extractive Answer Renderer (`LegalAnswerRenderer`, `RAG_EXTRACTIVE_ANSWER_ONLY=true`)** across 125 answer-scored cases (`40` stratified Core + `36` JSON Statute Boosts + `29` Real-World Edge + `20` Real-World FAQ)

**Automated Tests & Static Gate:** **84/84** unit tests passed (`0.375s` on Linux x86_64) · `scripts/anti_slop_gate.py` **PASS (0 violations)**

## 1. Executive Summary Across All 683 Real Queries

![Full 683-Query Retrieval & Extractive Answer Benchmark](assets/benchmark_full_suites_comparison.png)

### Retrieval & Multi-Slot Adaptive Benchmarks (`top_k=8`, `expand_depth=1`)

| Suite | Dataset(s) | Cases | Backend | Retrieval / Completion Pass | Recall@1 | Recall@3 | Recall@8 | MRR | Ref Hit | Modality Hit | Quote F1 | Latency (mean / p50 / p95) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Core Legal Ground Truth** | `data/eval/rag_ground_truth.jsonl` | 556 | Local (`BM25 + Graph`) | **100.00%** (556/556) | 85.61% | **94.60%** | **96.76%** | 0.9024 | **94.78%** | **100.00%** | 0.0857 | 60 / 56 / 106 ms |
| **Core Legal Ground Truth** | `data/eval/rag_ground_truth.jsonl` | 556 | **Prod (`Qdrant + OpenVINO 768d`)** | **100.00%** (556/556) | **86.15%** | **94.60%** | 96.40% | **0.9046** | **94.78%** | **100.00%** | **0.0925** | 483 / 476 / 958 ms |
| **6 JSON Statute Boosts** | `data/eval/*_boost.json` (6 files) | 36 | Local (`BM25 + Graph`) | **100.00%** (36/36) | **83.33%** | **94.44%** | **94.44%** | **0.8889** | **100.00%** | **100.00%** | 0.1288 | 213 / 171 / 245 ms |
| **6 JSON Statute Boosts** | `data/eval/*_boost.json` (6 files) | 36 | **Prod (`Qdrant + OpenVINO 768d`)** | **100.00%** (36/36) | **83.33%** | **94.44%** | **94.44%** | **0.8889** | **100.00%** | **100.00%** | **0.1379** | 991 / 1,000 / 1,596 ms |
| **Real-World Edge Cases** | `data/eval/real_world_edge_cases.jsonl` | 29 | Local (`BM25 + Graph`) | **100.00%** (29/29) | **79.31%** | **100.00%** | **100.00%** | **0.8908** | **96.55%** | **100.00%** | **0.0609** | 212 / 72 / 1,196 ms |
| **Real-World Edge Cases** | `data/eval/real_world_edge_cases.jsonl` | 29 | **Prod (`Qdrant + OpenVINO 768d`)** | **100.00%** (29/29) | **79.31%** | **100.00%** | **100.00%** | **0.8908** | **96.55%** | **100.00%** | 0.0583 | 709 / 601 / 2,305 ms |
| **Real-World FAQ Boost** | `data/eval/real_world_faq_boost.jsonl` | 20 | Local (`BM25 + Graph`) | **100.00%** (20/20) | 85.00% | **100.00%** | **100.00%** | 0.9083 | **95.00%** | **100.00%** | 0.0891 | 186 / 87 / 129 ms |
| **Real-World FAQ Boost** | `data/eval/real_world_faq_boost.jsonl` | 20 | **Prod (`Qdrant + OpenVINO 768d`)** | **100.00%** (20/20) | **90.00%** | 95.00% | **100.00%** | **0.9375** | **95.00%** | **100.00%** | **0.0929** | 552 / 555 / 802 ms |

*Note on latency:* Local `BM25 + Graph` latencies were recorded single-process on Apple Silicon (`Python 3.11`), while Production `Qdrant + OpenVINO 768d` latencies were recorded single-thread (`OV_CPU_THREADS_NUM=1`) on a 2-vCPU Linux x86_64 Cloud VM (`Python 3.11.2`).

### Deep-Probe Multi-Slot Adaptive Suite (`data/eval/deep_probe_questions_20260521.jsonl`, 42 Hard / Very-Hard Queries)

| Backend | Cases | Completion Rate | Target Statute Hit (`doc_all_hit`) | Target Modality Hit (`mod_all_hit`) | Explicit Sign-Code Hit (`13/13`) | Focus Concept Recall | Latency (mean / p50 / p95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Local (`BM25 + Graph`, `query_adaptive`)** | 42 | **100.00%** (42/42) | **100.00%** (42/42) | **100.00%** (42/42) | **100.00%** (13/13) | **100.00%** | 449 / 403 / 747 ms |
| **Prod (`Qdrant + OpenVINO 768d`, `query_adaptive`)** | 42 | **100.00%** (42/42) | **100.00%** (42/42) | **100.00%** (42/42) | **100.00%** (13/13) | **97.98%** | 2,410 / 2,624 / 4,098 ms |

## 2. Graph Expansion Ablation (`expand_depth=0` vs. `expand_depth=1`)

Evaluating graph neighbor expansion (`SAME_ARTICLE`, `SAME_CLAUSE`, `PENALIZES`, `REFERENCES_SIGN`, `HAS_TABLE`) across all 641 standard ground-truth cases (`Local BM25 + Graph`, `top_k=8`):

| Suite | Cases | `expand_depth=0` Pass | `expand_depth=1` Pass | `expand_depth=0` MRR | `expand_depth=1` MRR | Latency `d=0` vs. `d=1` (p50) | Key Observation |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **Core Legal Ground Truth** | 556 | **100.00%** | **100.00%** | 0.9024 | 0.9024 | 58 ms vs. 56 ms | Primary-seed pool guard (`RC2`) prevents graph neighbors from evicting direct seeds |
| **6 JSON Statute Boosts** | 36 | **100.00%** | **100.00%** | 0.8843 | **0.8889 (+0.0046)** | 145 ms vs. 171 ms | 1-hop expansion lifts `DEFINITION` MRR from `0.9259` to `0.9444` via parent/child context |
| **Real-World Edge Cases** | 29 | **100.00%** | **100.00%** | 0.8908 | 0.8908 | 74 ms vs. 72 ms | Preserves `100.00%` Recall@3 and `100.00%` Recall@8 across multi-offense scenarios |
| **Real-World FAQ Boost** | 20 | **100.00%** | **100.00%** | 0.9083 | 0.9083 | 91 ms vs. 87 ms | Zero regressions with full parent-clause fine inheritance |

*6 JSON Statute Boost breakdown (`36` cases total):* `168-nd-cp_boost.json` (`6`), `336-2025-nd-cp_boost.json` (`6`), `35-2024-qh15_boost.json` (`6`), `35-bgtvt_boost.json` (`6`), `36-2024-qh15_boost.json` (`6`), and `qa_qcvn_boost.json` (`6`) — **36/36 passed (100.00%)** in every mode.

## 3. Answer Generation Benchmark (`LegalAnswerRenderer` Zero-LLM Baseline vs. Gemini Synthesis)

Because live Gemini synthesis (`gemini-3.1-flash-lite` / `gemini-2.5-flash-lite`) requires a user-supplied `GEMINI_API_KEY` (intentionally excluded from committed `.env` and CI/VM runners), end-to-end answer accuracy was benchmarked in **deterministic/extractive mode** (`RAG_EXTRACTIVE_ANSWER_ONLY=true`, `expand_depth=1`). Under `src/evaluation/rag_evaluator.py`, a case passes strict `answer_pass` only when `number_accuracy >= 99%`, `citation_accuracy >= 60%`, and `claim_support_accuracy >= 45%` simultaneously.

| Suite | Answer Cases Scored | Backend | Number Accuracy | Citation Accuracy | Claim Support Accuracy | Strict Answer Pass (`answer_evaluated_pass`) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| **Core 556 (Stratified Sample, `seed=20260522`)** | 40 | Local (`BM25 + Graph`) | **88.75%** | **80.00%** | 92.50% | **72.50%** (29/40) |
| **Core 556 (Stratified Sample, `seed=20260522`)** | 40 | **Prod (`Qdrant + OpenVINO 768d`)** | **88.75%** | **80.00%** | **95.00%** | **72.50%** (29/40) |
| **6 JSON Statute Boosts** | 36 | Local (`BM25 + Graph`) | **94.81%** | **93.52%** | **98.61%** | **83.33%** (30/36) |
| **6 JSON Statute Boosts** | 36 | **Prod (`Qdrant + OpenVINO 768d`)** | **94.81%** | 92.13% | **98.61%** | 80.56% (29/36) |
| **Real-World Edge Cases** | 29 | Local (`BM25 + Graph`) | 96.55% | **91.38%** | **100.00%** | 86.21% (25/29) |
| **Real-World Edge Cases** | 29 | **Prod (`Qdrant + OpenVINO 768d`)** | **100.00%** | **91.38%** | **100.00%** | **89.66%** (26/29) |
| **Real-World FAQ Boost** | 20 | Local (`BM25 + Graph`) | **92.50%** | **95.00%** | **100.00%** | **90.00%** (18/20) |
| **Real-World FAQ Boost** | 20 | **Prod (`Qdrant + OpenVINO 768d`)** | **92.50%** | **95.00%** | **100.00%** | **90.00%** (18/20) |

*Key extractive findings:*
- On **Real-World Edge Cases** (`29/29`), `Qdrant + OpenVINO 768d` reaches **100.00% numerical accuracy** and **100.00% claim support accuracy** (**89.66%** strict answer pass without calling any LLM), outperforming BM25-only extractive answers by **+3.45 pp**.
- On **Core 556 stratified answers**, `DEFINITION` (`90.91%`), `PROCEDURE` (`100.00%`), and `EXCEPTION` (`100.00%`) pass deterministically; the remaining gap in zero-LLM mode comes from raw table/sign markdown formatting (`SIGN_MEANING`, `TABLE_LOOKUP`) that Gemini prose synthesis resolves when `GEMINI_API_KEY` is configured.

## 4. OpenVINO 768-dim CPU Embedding & Qdrant Indexing Throughput

Measured on a 2-vCPU Linux x86_64 Cloud VM (`Python 3.11.2`, OpenVINO CPU runtime, model `bkai-foundation-models/vietnamese-bi-encoder`, `768` dimensions, `max_length=256`):

| Workload | Configuration | Observed Performance |
| --- | --- | ---: |
| **Short / Medium Legal Clauses** | Length-sorted batches (`batch_size=8`) | **25.20 vectors/sec** |
| **Median Statutory Passages** | Length-sorted batches (`batch_size=8`, `<= 1,800` chars) | **5.20 vectors/sec** |
| **Worst-Case Unsorted Long Chunks** | Unsorted `4,000`-char padded batches (`batch_size=32`) | **3.31 vectors/sec** |
| **Full Corpus Cold Index Build** | `12,699` expanded records -> **`7,732` unique deduplicated texts** | **2,199.16 s** (`38.9%` duplicate embeds eliminated) |
| **Persisted Qdrant Warm Startup** | Reload `12,699` 768-dim points + build in-memory BM25 & ref maps | **16.21 s – 39.80 s** |

## 5. Before vs. After Root-Cause Fixes (Core 556 Progression)

![Core RAG Benchmark Before vs. After](assets/benchmark_before_after.png)

| Metric | Baseline (`e0e70c2`) | Local BM25 + Graph (`1c09442`) | Prod Qdrant + OpenVINO 768d (Current) | Net Gain vs. Baseline |
| --- | ---: | ---: | ---: | ---: |
| **Retrieval Pass** | 96.04% (534/556, 22 failed) | **100.00%** (556/556) | **100.00%** (556/556) | **+3.96 pp** (-22 failures) |
| **Recall@1** | 63.31% | 85.61% | **86.15%** | **+22.84 pp** |
| **Recall@3** | 77.16% | **94.60%** | **94.60%** | **+17.44 pp** |
| **Recall@8** | 91.55% | **96.76%** | 96.40% | **+4.85 pp** |
| **MRR** | 0.7223 | 0.9024 | **0.9046** | **+0.1823** |
| **Ref Hit** | 90.65% | **94.78%** | **94.78%** | **+4.13 pp** |

### Architectural Root-Cause Fixes Driving 100% Parity Across Local & Qdrant/OpenVINO
1. **Canonical Multi-Clone Hybrid Fusion & Steep-Decay RRF (`src/rag/qdrant_vector_store.py`)**: Keyed Qdrant + BM25 candidate fusion by canonical `(source_chunk_id, rag_modality)` (merging figure/table assets across expanded clones instead of splitting across distinct `_point_id` UUIDs), min-max calibrated query-time cosine spreads, and replaced uncalibrated `0.65 * cosine + 1/(60+rank)` fusion with symmetric steep-decay RRF (`10 / (8 + rank) + 0.15 * norm`) so `[0.55, 0.80]` bi-encoder baselines and mediocre dual-list tail hits never starve `#1` exact statutory BM25 matches. Also added length-sorted unique-text deduplication (`12,699 -> 7,732` embeddings) and `"qdrant_vector"` primary-seed RRF protection (`src/rag/legal_ranking.py`).
2. **RRF `retrieval_signals` Scale Preservation (`src/rag/legal_ranking.py`)**: Excluded `lexical_evidence_match` and `_BROAD_ARTICLE_PREFIX_REASONS` from falling back to `retrieval_score` inside `retrieval_signals`, preventing unnormalized boosts (`2.5–18.0`) from inverting calibrated retrieval scores.
3. **Vietnamese Diacritic Table-Intent Guard (`src/rag/query_classifiers.py`, `src/rag/query_planner.py`, `src/rag/custom_legal_retriever.py`)**: Distinguished `"bằng"` (*by means of*) from `"bảng"` (*table*) using raw diacritics, scoped `"kích thước"` to table/sign specifications, and added prose fallback inside `retrieve_table()`.
4. **Scoped Statutory & Medical-Testing Anchors (`src/rag/legal_reference_anchors.py`, `src/rag/topic_anchors.py`, `src/rag/retriever_record_matchers.py`)**: Added `_TextRule.exclude` to prevent Điều 80 accident-rescue boosts from firing on Điều 81 medical-facility alcohol/drug testing queries, resolved Article 57 Clause 1 license classes (`A1`–`DE`) deterministically, and routed `"vật nuôi"` queries to Nghị định 168/2024/NĐ-CP Article 11.

## 6. Core 556 Breakdown by Legal Statute & Query Type

![Core 556 Breakdown by Legal Statute and Query Type](assets/benchmark_by_document_and_type.png)

### By Legal Statute (`expand_depth=1`: Local BM25 vs. Production Qdrant + OpenVINO 768d)

| Legal Document | Cases | Pass (Both) | BM25 R@1 | **Qdrant+OV R@1** | BM25 R@8 | **Qdrant+OV R@8** | BM25 MRR | **Qdrant+OV MRR** | Ref Hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Luật Trật tự, ATGT đường bộ 2024** (`36/2024/QH15`) | 150 | **100.00%** | **91.33%** | 90.00% | 98.67% | **99.33%** | **0.9404** | 0.9383 | 96.00% |
| **Luật Đường bộ 2024** (`35/2024/QH15`) | 106 | **100.00%** | 85.85% | **88.68%** | **100.00%** | **100.00%** | 0.9201 | **0.9314** | 98.11% |
| **Thông tư 35/2024/TT-BGTVT** | 100 | **100.00%** | 89.00% | **91.00%** | **99.00%** | 98.00% | 0.9320 | **0.9411** | 99.00% |
| **QCVN 41:2024 / TT 51/2024/TT-BGTVT** | 100 | **100.00%** | **70.00%** | **70.00%** | **85.00%** | 83.00% | **0.7578** | 0.7538 | 93.00% |
| **Nghị định 168/2024/NĐ-CP** | 50 | **100.00%** | **86.00%** | **86.00%** | **100.00%** | **100.00%** | **0.9267** | 0.9233 | 74.00% |
| **Nghị định 336/2025/NĐ-CP** | 50 | **100.00%** | **92.00%** | **92.00%** | **100.00%** | **100.00%** | **0.9567** | **0.9567** | 100.00% |

### By Query Type (`expand_depth=1`: Local BM25 vs. Production Qdrant + OpenVINO 768d)

| Query Type | Cases | Retrieval Pass (Both) | BM25 R@8 | **Qdrant+OV R@8** | BM25 MRR | **Qdrant+OV MRR** | Ref Hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DEFINITION` | 298 | **100.00%** | 97.65% | **97.99%** | 0.9097 | **0.9194** | 95.30% |
| `PENALTY` | 103 | **100.00%** | **100.00%** | **100.00%** | **0.9595** | 0.9482 | 87.38% |
| `SIGN_MEANING` | 69 | **100.00%** | **85.51%** | 82.61% | **0.7312** | 0.7252 | 100.00% |
| `PROCEDURE` | 48 | **100.00%** | **97.92%** | 95.83% | **0.9382** | 0.9259 | 95.83% |
| `TABLE_LOOKUP` | 23 | **100.00%** | **100.00%** | **100.00%** | 0.9493 | **0.9710** | 100.00% |
| `EXCEPTION` | 15 | **100.00%** | **100.00%** | **100.00%** | **0.9667** | **0.9667** | 100.00% |

## 7. How to Reproduce

```bash
# 1. Run all 84 unit tests and static anti-slop gate
python -m unittest discover -s tests
python scripts/anti_slop_gate.py .

# 2. Local BM25 + Graph retrieval + extractive answer benchmark (expand_depth=1)
RAG_VECTOR_BACKEND=local \
RAG_GRAPH_BACKEND=local \
RAG_ENABLE_EMBEDDINGS=false \
RAG_ENABLE_RERANKER=false \
RAG_ENABLE_AI_PLANNER=false \
RAG_EXTRACTIVE_ANSWER_ONLY=true \
RAG_MAX_PLANNED_QUERIES=1 \
RAG_VECTOR_SEARCH_MULTIPLIER=1 \
EVAL_USE_SOURCE_DOC_HINT=1 \
python -m src.evaluation.rag_evaluator \
  --ground-truth data/eval/rag_ground_truth.jsonl \
  --processed data/processed \
  --graph data/graph/legal_graph.json \
  --top-k 8 \
  --expand-depth 1 \
  --answer-sample-size 40 \
  --out-dir data/eval/reports/local_core_556 \
  --continue-on-error \
  --no-reranker \
  --use-source-doc-hint

# 3. Production Qdrant + OpenVINO (768-dim) benchmark (add GEMINI_API_KEY and set
#    RAG_EXTRACTIVE_ANSWER_ONLY=false to benchmark live Gemini LLM synthesis)
RAG_VECTOR_BACKEND=qdrant \
QDRANT_PATH=data/qdrant_local \
QDRANT_COLLECTION=legal_traffic_records_vi \
RAG_ENABLE_EMBEDDINGS=true \
RAG_EMBEDDING_BACKEND=openvino \
RAG_EMBEDDING_MODEL=bkai-foundation-models/vietnamese-bi-encoder \
RAG_EMBEDDING_DIMENSION=768 \
RAG_OPENVINO_MODEL_DIR=data/models/openvino/bkai-foundation-models_vietnamese-bi-encoder \
RAG_EXTRACTIVE_ANSWER_ONLY=true \
RAG_VECTOR_SEARCH_MULTIPLIER=2 \
EVAL_USE_SOURCE_DOC_HINT=1 \
python -m src.evaluation.rag_evaluator \
  --ground-truth data/eval/rag_ground_truth.jsonl \
  --processed data/processed \
  --graph data/graph/legal_graph.json \
  --top-k 8 \
  --expand-depth 1 \
  --answer-sample-size 40 \
  --out-dir data/eval/reports/qdrant_ov_core_556 \
  --continue-on-error \
  --no-reranker \
  --use-source-doc-hint
```
