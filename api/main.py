"""
Traffic Law AI API Server.

This module provides a FastAPI-based web server for legal traffic law Q&A.
It supports text-based queries, traffic sign identification, and image-based sign recognition.
"""

import asyncio
import io
import json
import logging
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
genai: Any = None
types: Any = None
try:
    from google import genai as _genai_mod
    from google.genai import types as _types_mod

    genai = _genai_mod
    types = _types_mod
except ImportError:  # pragma: no cover - allow offline tests without google-genai SDK
    genai = None
    types = None
from PIL import Image, UnidentifiedImageError

from src.rag.legal_graph_rag import LegalGraphRAG
from src.rag.legal_utils import (
    ascii_lower,
    format_reference,
    normalize_sign_code,
    public_asset_path,
    record_image_paths,
    source_text,
)
from src.rag.model_policy import generate_content_with_fallback
from src.rag.query_preprocessor import PreparedQuery, prepare_chat_query
from src.rag.source_catalog import source_catalog_payload, source_info_for_document
from api.trace_helpers import (
    _answer_trace,
    _api_image_limit,
    _auto_claim_verification,
    _context_images,
    _dedupe_records,
    _env_int,
    _graph_store_stats,
    _graph_trace,
    _matches_source_filters,
    _maybe_graph_trace,
    _record_payload,
    _snippet,
    _verify_claims,
)

load_dotenv(override=False)
logger = logging.getLogger("traffic_law_api")

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GENAI_API_KEY")
client = genai.Client(api_key=api_key) if (api_key and genai is not None) else None
MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "GIF"}

app = FastAPI(
    title="Luật Giao Thông AI",
    description="Hệ thống hỏi đáp pháp luật giao thông đường bộ Việt Nam.",
    version="1.1.0"
)

def _resolve_cors_origins() -> List[str]:
    raw = os.getenv("CORS_ALLOW_ORIGINS", "").strip()
    if raw:
        parsed = [item.strip() for item in raw.split(",") if item.strip() and item.strip() != "*"]
        if parsed:
            return parsed
    return [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8002",
        "http://127.0.0.1:8002",
    ]


_CORS_ORIGINS = _resolve_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=("*" not in _CORS_ORIGINS),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
processed_dir = os.path.join(project_root, "data", "processed")
if os.path.exists(processed_dir):
    app.mount("/processed", StaticFiles(directory=processed_dir), name="processed")

@lru_cache(maxsize=1)
def get_rag() -> LegalGraphRAG:
    """Provides a singleton instance of the RAG engine."""
    enable_reranker = os.getenv("RAG_ENABLE_RERANKER", "false").lower() in {"1", "true", "yes", "on"}
    return LegalGraphRAG(
        "data/processed",
        graph_path="data/graph/legal_graph.json",
        use_reranker=enable_reranker,
    )

def _traffic_sign_query_hints(description: str, user_query: str = "") -> str:
    """Generates visual and legal hints for sign-related queries."""
    text = f"{description} {user_query}".lower()
    hints = ["QCVN 41:2024", "Thông tư 51/2024", "biển báo cấm", "Phụ lục B"]

    sign_hints = []
    if re.search(r"\bP\s*\.?\s*\d{2,3}[a-zđ]?\b", text, re.IGNORECASE):
        sign_hints.extend(re.findall(r"\bP\s*\.?\s*\d{2,3}[a-zđ]?\b", f"{description} {user_query}", re.IGNORECASE))

    mappings = {
        "ngược chiều": "P.102", "no entry": "P.102", "thanh ngang": "P.102",
        "vạch ngang trắng": "P.102", "vạch trắng": "P.102",
        "đường cấm": "P.101", "ô tô": "P.103a", "xe máy": "P.104",
        "xe tải": "P.106a", "người đi bộ": "P.112", "rẽ trái": "P.123a",
        "rẽ phải": "P.123b", "quay đầu": "P.124a", "vượt": "P.125",
        "tốc độ": "P.127", "dừng": "P.130", "đỗ": "P.131",
        "trẻ em": "W.225", "học sinh": "W.225", "tam giác": "biển báo nguy hiểm",
        "nền vàng": "biển báo nguy hiểm", "đèn tín hiệu": "W.209",
    }
    for phrase, code in mappings.items():
        if phrase in text: sign_hints.append(code)

    deduped = list(dict.fromkeys(x.strip() for x in [*hints, *sign_hints] if x and x.strip()))
    return ". ".join(deduped)

def _parse_vision_json(text: str) -> Dict[str, Any]:
    """Extracts structured JSON from Vision model output."""
    if not text: return {}
    cleaned = re.sub(r"```(?:json)?", "", text.strip()).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        codes = re.findall(r"\b(?:P|W|R|I|S|IE)\.?\d{2,3}[a-zđ]?\b", text, re.IGNORECASE)
        return {"candidate_codes": list(dict.fromkeys(codes)), "is_traffic_sign": bool(codes)}

def _vision_candidate_codes(vision: Dict[str, Any]) -> List[str]:
    raw_values: List[Any] = []
    for key in ["candidate_codes", "alternatives"]:
        value = vision.get(key)
        if isinstance(value, list):
            raw_values.extend(value)
    codes: List[str] = []
    for item in raw_values:
        if isinstance(item, dict):
            item = item.get("code") or item.get("sign_code") or item.get("id")
        code = normalize_sign_code(str(item or ""))
        if code:
            codes.append(code)
    return list(dict.fromkeys(codes))[:6]

def _trusted_vision_codes(rag: LegalGraphRAG, vision: Dict[str, Any]) -> List[str]:
    try:
        confidence = float(vision.get("confidence") or 0)
    except Exception:
        confidence = 0.0
    codes = [
        code
        for code in _vision_candidate_codes(vision)
        if rag.retriever.sign_catalog.lookup(code)
    ]
    if confidence >= 0.58:
        return codes[:4]
    if len(codes) == 1 and confidence >= 0.45:
        return codes[:1]
    return []

def _vision_text(vision: Dict[str, Any]) -> str:
    values: List[str] = []
    for key in ["raw_description", "shape", "dominant_colors", "symbol", "text", "sign_group"]:
        value = vision.get(key)
        if isinstance(value, list):
            values.extend(str(item) for item in value if item)
        elif value:
            values.append(str(value))
    return ". ".join(values)

def _sign_image_query(vision: Dict[str, Any], trusted_codes: List[str], user_query: str) -> str:
    visual_desc = _vision_text(vision)
    if trusted_codes:
        code_text = " ".join(trusted_codes)
        return (
            f"Biển báo {code_text}. {visual_desc}. "
            "Tra cứu ý nghĩa, hình dạng nhận dạng, phạm vi áp dụng, căn cứ hình ảnh gốc trong QCVN 41:2024 "
            "và nếu đi trái hiệu lệnh biển báo thì mức xử phạt liên quan theo Nghị định 168/2024/NĐ-CP. "
            f"Câu hỏi người dùng: {user_query}"
        )
    hints = _traffic_sign_query_hints(visual_desc, user_query)
    return (
        f"{hints}. {visual_desc}. "
        "Ảnh biển báo chưa đủ chắc chắn mã số; tra cứu nhóm biển, ý nghĩa, căn cứ gốc và nêu rõ nếu cần xác nhận thêm. "
        f"Câu hỏi người dùng: {user_query}"
    )

def _references(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Formats source records for API metadata."""
    def images_for_doc(doc: Dict[str, Any]) -> List[str]:
        return [public_asset_path(path) for path in record_image_paths(doc)]

    references = []
    for d in docs:
        images = images_for_doc(d)
        ref = d.get("legal_reference") or {}
        doc_name = d.get("doc_name") or ref.get("document")
        document_source = source_info_for_document(doc_name)
        references.append({
            "source_chunk_id": d.get("source_chunk_id"),
            "reference_text": format_reference(d),
            "doc_name": doc_name,
            "document_source": document_source,
            "modality": d.get("rag_modality"),
            "legal_reference": ref,
            "page_start": ref.get("page_start") or d.get("page_start"),
            "page_end": ref.get("page_end") or d.get("page_end"),
            "image": images[0] if images else "",
            "images": images,
            "retrieval_reasons": d.get("retrieval_reasons", []),
            "retrieval_score": d.get("retrieval_score"),
            "retrieval_slot_id": d.get("retrieval_slot_id"),
            "retrieval_slot_facet": d.get("retrieval_slot_facet"),
            "excerpt": _snippet(source_text(d), 900),
            "penalties": d.get("penalties") or {},
        })
    return references

def _timeout_fallback_result(rag: LegalGraphRAG, query: str) -> Dict[str, Any]:
    plan, profile = rag._build_query_profile(query)
    budget = dict(getattr(profile, "retrieval_budget", None) or {})
    budget["top_k"] = min(int(budget.get("top_k") or 20), _env_int("RAG_TIMEOUT_FALLBACK_TOP_K", 20, minimum=6, maximum=48))
    budget["expand_depth"] = min(int(budget.get("expand_depth") or 1), _env_int("RAG_TIMEOUT_FALLBACK_EXPAND_DEPTH", 1, minimum=0, maximum=2))
    budget["max_contexts"] = min(int(budget.get("max_contexts") or 16), _env_int("RAG_TIMEOUT_FALLBACK_CONTEXTS", 16, minimum=4, maximum=40))
    profile.retrieval_budget = budget
    docs = rag._retrieve_direct(query, plan, profile)
    docs = docs[: _env_int("RAG_TIMEOUT_FALLBACK_CONTEXTS", 16, minimum=4, maximum=40)]
    deterministic = rag._deterministic_structured_answer(query, docs)
    answer = deterministic or rag._extractive_answer(query, docs)
    images = rag._context_images(docs, limit=_api_image_limit())
    return {
        "answer": answer,
        "contexts": docs,
        "references": rag.format_references(docs),
        "images": images,
        "query_analysis": rag._analysis_payload(plan, profile),
        "metadata": {
            "route": "timeout_fallback",
            "sequential": False,
            "reason": "full_query_exceeded_deadline",
        },
    }

def _prepare_query_for_chat(client: Any, query: str, chat_history: List[Dict[str, Any]]) -> PreparedQuery:
    return prepare_chat_query(client, query, chat_history)

def _attach_query_preprocessing(analysis: Dict[str, Any], prepared: PreparedQuery) -> Dict[str, Any]:
    payload = prepared.public_payload()
    analysis = dict(analysis or {})
    analysis["query_preprocessing"] = payload
    if prepared.missing_data_hints:
        existing = analysis.get("missing_data_hints") or []
        hints = []
        seen = set()
        for item in [*existing, *prepared.missing_data_hints]:
            text = str(item or "").strip()
            key = ascii_lower(text)
            if text and key not in seen:
                seen.add(key)
                hints.append(text)
        analysis["missing_data_hints"] = hints
    return analysis

@app.get("/health")
async def health():
    return {"status": "ok", "rag_loaded": get_rag.cache_info().currsize > 0}

@app.get("/system/status")
async def system_status():
    try:
        rag = get_rag()
        vector_store = rag.vector_store
        embedder = getattr(vector_store, "embedder", None)
        records = getattr(vector_store, "records", []) or []
        graph_store = rag.graph_store
        docs = Counter(
            str(record.get("doc_name") or (record.get("legal_reference") or {}).get("document") or "Không rõ")
            for record in records
        )
        modalities = Counter(str(record.get("rag_modality") or "text") for record in records)
        graph_stats = _graph_store_stats(graph_store)
        graph_path = Path(getattr(graph_store, "graph_path", "data/graph/legal_graph.json"))
        return {
            "status": "ok",
            "api_version": app.version,
            "rag_loaded": get_rag.cache_info().currsize > 0,
            "configured_vector_backend": getattr(getattr(rag, "config", None), "vector_backend", ""),
            "vector_backend": type(vector_store).__name__,
            "using_qdrant": type(vector_store).__name__ == "QdrantLegalVectorStore",
            "graph_backend": type(graph_store).__name__,
            "embedding_backend": os.getenv(
                "RAG_EMBEDDING_BACKEND",
                getattr(getattr(rag, "config", None), "embedding_backend", "openvino"),
            ),
            "embedding_runtime": type(embedder).__name__ if embedder is not None else "",
            "using_openvino": type(embedder).__name__ == "OpenVINOEmbedder",
            "embedding_model": getattr(
                vector_store,
                "embedding_model_name",
                getattr(getattr(rag, "config", None), "embedding_model", ""),
            ),
            "configured_embedding_dimension": getattr(getattr(rag, "config", None), "embedding_dimension", 768),
            "embedding_dimension": getattr(vector_store, "dimension", None),
            "openvino_device": os.getenv(
                "RAG_OPENVINO_DEVICE",
                getattr(getattr(rag, "config", None), "openvino_device", "CPU"),
            ),
            "openvino_model_dir": str(
                getattr(
                    embedder,
                    "model_dir",
                    getattr(getattr(rag, "config", None), "openvino_model_dir", ""),
                )
            ),
            "vector_record_count": len(records),
            "documents": [{"name": name, "count": count} for name, count in docs.most_common()],
            "document_sources": source_catalog_payload(),
            "modalities": [{"name": name, "count": count} for name, count in modalities.most_common()],
            "graph": {
                "loaded": bool(getattr(graph_store, "loaded", False)),
                "path": str(graph_path),
                "modified_time": graph_path.stat().st_mtime if graph_path.exists() else None,
                **graph_stats,
            },
            "qdrant_collection": getattr(getattr(rag, "config", None), "qdrant_collection", ""),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /system/status")
        raise HTTPException(status_code=500, detail="Internal server error.") from e

@app.get("/sources/search")
async def sources_search(
    q: str = Query("", max_length=800),
    document: str = Query(""),
    article: str = Query(""),
    clause: str = Query(""),
    point: str = Query(""),
    modality: str = Query(""),
    has_penalty: bool = Query(False),
    has_sign: bool = Query(False),
    has_table: bool = Query(False),
    has_procedure: bool = Query(False),
    limit: int = Query(30, ge=1, le=100),
):
    try:
        rag = get_rag()
        filters = {
            "documents": [document] if document else [],
            "modalities": [modality] if modality else [],
            "has_penalty": has_penalty,
            "has_sign": has_sign,
            "has_table": has_table,
            "has_procedure": has_procedure,
        }
        if q.strip():
            candidates = rag.vector_store.search(q.strip(), top_k=max(limit * 4, 80), filters=filters)
        else:
            candidates = [dict(record) for record in getattr(rag.vector_store, "records", []) or []]
        filtered = [
            record
            for record in candidates
            if _matches_source_filters(
                record,
                document=document,
                article=article,
                clause=clause,
                point=point,
                modality=modality,
                has_penalty=has_penalty,
                has_sign=has_sign,
                has_table=has_table,
                has_procedure=has_procedure,
            )
        ]
        records = _dedupe_records(filtered, limit=limit)
        return {
            "query": q,
            "count": len(records),
            "results": [_record_payload(record) for record in records],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /sources/search")
        raise HTTPException(status_code=500, detail="Internal server error.") from e

@app.get("/graph/trace")
async def graph_trace(
    query: str = Query("", max_length=800),
    source_chunk_ids: str = Query(""),
    depth: int = Query(3, ge=1, le=5),
    limit: int = Query(70, ge=10, le=180),
):
    try:
        rag = get_rag()
        ids = [item.strip() for item in re.split(r"[,;\n]+", source_chunk_ids or "") if item.strip()]
        if ids:
            records = rag.vector_store.by_source_chunk_ids(ids)
            known_ids = {record.get("source_chunk_id") or record.get("id") for record in records}
            records.extend({"source_chunk_id": source_id, "id": source_id} for source_id in ids if source_id not in known_ids)
        elif query.strip():
            records = rag.retrieve(query.strip(), top_k=8, expand_depth=1)
        else:
            records = []
        return {
            "query": query,
            "source_chunk_ids": ids,
            "seeds": [_record_payload(record, text_limit=500) for record in records[:12]],
            "trace": _graph_trace(rag, records, depth=depth, max_nodes=limit),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /graph/trace")
        raise HTTPException(status_code=500, detail="Internal server error.") from e

@app.post("/chat/verify")
async def chat_verify(answer: str = Form(...), source_chunk_ids: str = Form("")):
    try:
        rag = get_rag()
        ids = []
        try:
            parsed = json.loads(source_chunk_ids or "[]")
            if isinstance(parsed, list):
                ids = [str(item) for item in parsed if item]
        except Exception:
            ids = [item.strip() for item in re.split(r"[,;\n]+", source_chunk_ids or "") if item.strip()]
        records = rag.vector_store.by_source_chunk_ids(ids) if ids else []
        return _verify_claims(answer, records)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /chat/verify")
        raise HTTPException(status_code=500, detail="Internal server error.") from e

@app.post("/chat/analyze")
async def chat_analyze(query: str = Form(...), history: str = Form("[]")):
    """Analyzes query complexity and identified slots."""
    try:
        rag = get_rag()
        try:
            chat_history = json.loads(history)
        except Exception:
            chat_history = []

        prepared = _prepare_query_for_chat(rag.client, query, chat_history)
        search_query = prepared.effective_query
        analysis = rag.analyze_query(search_query)
        analysis = _attach_query_preprocessing(analysis, prepared)
        return {
            "query": query,
            "condensed_query": search_query if search_query != query else None,
            "query_preprocessing": prepared.public_payload(),
            "analysis": analysis
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /chat/analyze")
        raise HTTPException(status_code=500, detail="Internal server error.") from e

@app.post('/chat/text')
async def chat_text(query: str = Form(...), history: str = Form("[]")):
    try:
        rag = get_rag()
        try:
            chat_history = json.loads(history)
        except Exception:
            chat_history = []

        prepared = _prepare_query_for_chat(rag.client, query, chat_history)
        search_query = prepared.effective_query
        if prepared.was_preprocessed:
            logger.info("Prepared Search Query: %s", search_query)

        deadline = _env_int("RAG_CHAT_TEXT_DEADLINE_SECONDS", 300, minimum=30, maximum=600)
        try:
            result = await asyncio.wait_for(asyncio.to_thread(rag.query_adaptive, search_query), timeout=deadline)
        except asyncio.TimeoutError:
            logger.warning("/chat/text exceeded %ss; returning direct extractive fallback", deadline)
            result = await asyncio.to_thread(_timeout_fallback_result, rag, search_query)
        ans, docs = result["answer"], result["contexts"]
        analysis = result.get("query_analysis") or rag.analyze_query(search_query)
        analysis = _attach_query_preprocessing(analysis, prepared)
        extra = result.get("metadata") or {}
        extra["query_preprocessing"] = prepared.public_payload()

        images = _context_images(docs, limit=_api_image_limit())
        verification = _auto_claim_verification(ans, docs)
        answer_trace = _answer_trace(
            query=search_query,
            result=result,
            analysis=analysis,
            records=docs,
            verification=verification,
        )
        return {
            "answer": ans,
            "condensed_query": search_query if search_query != query else None,
            "query_preprocessing": prepared.public_payload(),
            "query_analysis": analysis,
            "images": images,
            "reference_images": images,
            "references": _references(docs),
            "answer_trace": answer_trace,
            "claim_verification": verification,
            "graph_trace": _maybe_graph_trace(rag, docs),
            "metadata": extra
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /chat/text")
        raise HTTPException(status_code=500, detail="Internal server error.") from e

@app.post('/chat/sign')
async def chat_sign(query: str = Form(...)):
    try:
        rag = get_rag()
        docs = await asyncio.to_thread(rag.retrieve_sign, query, 8)
        ans = await asyncio.to_thread(rag.generate_answer, query, docs)
        images = _context_images(docs, limit=_api_image_limit())
        analysis = rag.analyze_query(query)
        result = {
            "slots": (analysis.get("evidence_slots") or []),
            "metadata": {"route": "sign", "sequential": False, "plan_source": (analysis.get("plan") or {}).get("plan_source")},
        }
        verification = _auto_claim_verification(ans, docs)
        return {
            "answer": ans,
            "query_analysis": analysis,
            "reference_images": images,
            "references": _references(docs),
            "answer_trace": _answer_trace(query=query, result=result, analysis=analysis, records=docs, verification=verification),
            "claim_verification": verification,
            "graph_trace": _maybe_graph_trace(rag, docs),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /chat/sign")
        raise HTTPException(status_code=500, detail="Internal server error.") from e

@app.post('/chat/table')
async def chat_table(query: str = Form(...)):
    try:
        rag = get_rag()
        docs = await asyncio.to_thread(rag.retrieve_table, query, 8)
        ans = await asyncio.to_thread(rag.generate_answer, query, docs)
        images = _context_images(docs, limit=_api_image_limit())
        analysis = rag.analyze_query(query)
        result = {
            "slots": (analysis.get("evidence_slots") or []),
            "metadata": {"route": "table", "sequential": False, "plan_source": (analysis.get("plan") or {}).get("plan_source")},
        }
        verification = _auto_claim_verification(ans, docs)
        return {
            "answer": ans,
            "query_analysis": analysis,
            "table_images": images,
            "references": _references(docs),
            "answer_trace": _answer_trace(query=query, result=result, analysis=analysis, records=docs, verification=verification),
            "claim_verification": verification,
            "graph_trace": _maybe_graph_trace(rag, docs),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /chat/table")
        raise HTTPException(status_code=500, detail="Internal server error.") from e

@app.post('/chat/image')
async def chat_image(image: UploadFile = File(...), query: str = Form("")):
    """Multimodal sign identification."""
    try:
        if not client or types is None:
            raise HTTPException(status_code=503, detail="Gemini vision service is not configured.")
        image_bytes = await image.read(MAX_IMAGE_UPLOAD_BYTES + 1)
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Tệp ảnh tải lên đang trống.")
        if len(image_bytes) > MAX_IMAGE_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Kích thước ảnh vượt quá giới hạn 10MB.")
        try:
            probe_img = Image.open(io.BytesIO(image_bytes))
            img_format = (probe_img.format or "").upper()
            probe_img.verify()
            if img_format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(status_code=400, detail="Chỉ hỗ trợ định dạng ảnh JPEG, PNG, WEBP hoặc GIF.")
            user_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Tệp tải lên không phải hình ảnh hợp lệ.") from exc

        vision_prompt = (
            "Bạn là bộ nhận diện biển báo giao thông Việt Nam theo QCVN 41:2024.\n"
            "Hãy quan sát ảnh thật kỹ: hình dạng, màu nền, viền, ký hiệu ở giữa, chữ/số, mũi tên, phương tiện, người, công trường, trẻ em, đèn tín hiệu.\n"
            "Không được đoán mã nếu ký hiệu không rõ. Nếu không chắc, để candidate_codes rỗng và mô tả đặc điểm nhìn thấy.\n"
            "Chỉ trả về JSON object, không markdown, schema:\n"
            "{"
            "\"is_traffic_sign\": true,"
            "\"candidate_codes\": [\"P.102\"],"
            "\"alternatives\": [{\"code\":\"W.225\",\"reason\":\"...\"}],"
            "\"confidence\": 0.0,"
            "\"shape\": \"tròn/tam giác/chữ nhật/bát giác/khác\","
            "\"dominant_colors\": [\"đỏ\",\"vàng\"],"
            "\"symbol\": \"mô tả ký hiệu chính\","
            "\"text\": \"chữ/số nhìn thấy nếu có\","
            "\"sign_group\": \"cấm|nguy hiểm/cảnh báo|hiệu lệnh|chỉ dẫn|phụ|không rõ\","
            "\"raw_description\": \"mô tả ngắn, trung tính theo ảnh\""
            "}."
        )

        res, _model = await asyncio.to_thread(
            generate_content_with_fallback,
            client,
            contents=[vision_prompt, user_img],
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=2048),
            env_names=("RAG_VISION_MODEL",),
            vision=True,
            task="vision",
            logger=logger,
            label="Vision sign recognition",
        )
        vision = _parse_vision_json(res.text or "")
        rag = get_rag()
        trusted_codes = _trusted_vision_codes(rag, vision)

        if not vision.get("is_traffic_sign", True) and float(vision.get("confidence", 0)) < 0.4:
            return {"answer": "Không nhận diện được biển báo giao thông trong ảnh.", "references": []}

        final_query = _sign_image_query(vision, trusted_codes, query)
        result = await asyncio.to_thread(rag.query_adaptive, final_query)
        docs = result["contexts"]
        if trusted_codes:
            exact_sign_docs = rag.retriever.sign_catalog.records_for_codes(trusted_codes, per_code=8)
            merged_docs: List[Dict[str, Any]] = []
            seen = set()
            for doc in [*exact_sign_docs, *docs]:
                key = doc.get("source_chunk_id") or doc.get("id") or json.dumps(doc.get("legal_reference") or {}, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                merged_docs.append(doc)
            docs = merged_docs[:80]
            ans = await asyncio.to_thread(rag.generate_answer, final_query, docs)
        else:
            ans = result["answer"]
        images = _context_images(docs, limit=_api_image_limit())
        analysis = result.get("query_analysis") or {}
        verification = _auto_claim_verification(ans, docs)
        return {
            "answer": ans,
            "vision": {**vision, "trusted_codes": trusted_codes},
            "query_analysis": analysis,
            "metadata": result.get("metadata"),
            "reference_images": images,
            "references": _references(docs),
            "answer_trace": _answer_trace(query=final_query, result=result, analysis=analysis, records=docs, verification=verification),
            "claim_verification": verification,
            "graph_trace": _maybe_graph_trace(rag, docs),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /chat/image")
        raise HTTPException(status_code=500, detail="Internal server error while processing image query.") from e

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)
