"""Graph trace, source filtering, claim verification, and answer-trace helpers for the API."""

import json
import logging
import re
from collections import Counter
from typing import Any, Dict, List

from src.rag.legal_graph_rag import LegalGraphRAG
from src.rag.legal_utils import (
    ascii_lower,
    format_reference,
    public_asset_path,
    record_image_paths,
    source_text,
)
from src.rag.rag_environment import _env_bool, _env_int
from src.rag.source_catalog import source_info_for_document

logger = logging.getLogger("traffic_law_api")


def _api_image_limit() -> int:
    return _env_int("RAG_API_IMAGE_LIMIT", 16, minimum=0, maximum=80)


def _snippet(text: str, limit: int = 800) -> str:
    compact = re.sub(r"\s+", " ", text or "").strip()
    if len(compact) <= limit:
        return compact
    return compact[: max(0, limit - 1)].rstrip() + "…"


def _context_images(docs: List[Dict[str, Any]], *, limit: int = 80) -> List[str]:
    ranked: List[tuple[int, str]] = []
    seen = set()
    for idx, doc in enumerate(docs):
        modality = str(doc.get("rag_modality") or "")
        slot = str(doc.get("retrieval_slot_facet") or "")
        reason_text = " ".join(str(x) for x in (doc.get("retrieval_reasons") or []))
        priority = 50 + idx
        if modality == "sign":
            priority = 0 + idx
        elif slot == "source_image":
            priority = 10 + idx
        elif modality in {"figure", "table"}:
            priority = 20 + idx
        elif "legal_detail" in reason_text or "document_overview" in reason_text:
            priority = 35 + idx
        for path in record_image_paths(doc):
            public = public_asset_path(path)
            if public and public not in seen:
                seen.add(public)
                ranked.append((priority, public))
    return [path for _priority, path in sorted(ranked, key=lambda item: item[0])[:limit]]


def _record_payload(record: Dict[str, Any], *, text_limit: int = 1200) -> Dict[str, Any]:
    ref = record.get("legal_reference") or {}
    images = [public_asset_path(path) for path in record_image_paths(record)]
    doc_name = record.get("doc_name") or ref.get("document")
    return {
        "source_chunk_id": record.get("source_chunk_id") or record.get("id"),
        "record_id": record.get("record_id") or record.get("id"),
        "reference_text": format_reference(record),
        "doc_name": doc_name,
        "document_source": source_info_for_document(doc_name),
        "modality": record.get("rag_modality") or record.get("type") or "text",
        "legal_reference": ref,
        "page_start": ref.get("page_start") or record.get("page_start"),
        "page_end": ref.get("page_end") or record.get("page_end"),
        "retrieval_score": record.get("retrieval_score"),
        "retrieval_reasons": record.get("retrieval_reasons") or [],
        "retrieval_slot_id": record.get("retrieval_slot_id"),
        "retrieval_slot_facet": record.get("retrieval_slot_facet"),
        "images": images,
        "image": images[0] if images else "",
        "excerpt": _snippet(source_text(record), text_limit),
        "penalties": record.get("penalties") or {},
        "rag_metadata": record.get("rag_metadata") or {},
    }


def _node_label(node: Dict[str, Any]) -> str:
    node_type = node.get("type") or "node"
    if node_type == "document":
        return str(node.get("name") or node.get("id") or "document")
    if node_type in {"article", "clause", "point"}:
        bits = [node_type]
        if node.get("num"):
            bits.append(str(node["num"]))
        if node.get("doc_name"):
            bits.append(str(node["doc_name"]))
        return " ".join(bits)
    ref = node.get("legal_reference") or {}
    parts = []
    if ref.get("point"):
        parts.append(f"Điểm {ref.get('point')}")
    if ref.get("clause"):
        parts.append(f"Khoản {ref.get('clause')}")
    if ref.get("article"):
        parts.append(f"Điều {ref.get('article')}")
    if ref.get("document") or node.get("doc_name"):
        parts.append(str(ref.get("document") or node.get("doc_name")))
    if parts:
        return ", ".join(parts)
    return str(node.get("code") or node.get("normalized_code") or node.get("id") or node_type)


def _node_payload(node: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": node.get("id"),
        "type": node.get("type"),
        "label": _node_label(node),
        "doc_name": node.get("doc_name") or node.get("name"),
        "legal_reference": node.get("legal_reference") or {},
        "source_chunk_id": node.get("source_chunk_id") or node.get("id"),
        "page_start": node.get("page_start"),
        "page_end": node.get("page_end"),
        "graph_distance": node.get("graph_distance"),
        "graph_cost": node.get("graph_cost"),
        "graph_via": node.get("graph_via"),
    }


def _neo4j_edges_between(graph_store: Any, node_ids: set[str], *, limit: int = 140) -> List[Dict[str, Any]]:
    if not node_ids or not hasattr(graph_store, "driver"):
        return []
    try:
        with graph_store.driver.session(database=graph_store.config.neo4j_database) as session:
            rows = session.run(
                """
                MATCH (a:LegalNode)-[r]->(b:LegalNode)
                WHERE a.id IN $ids AND b.id IN $ids
                RETURN a.id AS source, b.id AS target, type(r) AS type, r.data_json AS data_json
                LIMIT $limit
                """,
                ids=list(node_ids),
                limit=limit,
            )
            edges = []
            for row in rows:
                try:
                    data = json.loads(row["data_json"] or "{}")
                except Exception:
                    data = {}
                edges.append({
                    "source": row["source"],
                    "target": row["target"],
                    "type": row["type"] or data.get("type") or "RELATED",
                    "raw": data.get("raw") or "",
                    "target_ref": data.get("target_ref") or "",
                })
            return edges
    except Exception as exc:
        logger.warning("Could not read Neo4j trace edges: %s", exc)
        return []


def _graph_store_stats(graph_store: Any) -> Dict[str, Any]:
    if hasattr(graph_store, "nodes") and hasattr(graph_store, "out_edges"):
        graph_nodes = getattr(graph_store, "nodes", {}) or {}
        graph_out_edges = getattr(graph_store, "out_edges", {}) or {}
        edge_types = Counter(
            str(edge.get("type") or "RELATED")
            for edges in graph_out_edges.values()
            for edge in edges
        )
        node_types = Counter(str(node.get("type") or "unknown") for node in graph_nodes.values())
        return {
            "node_count": len(graph_nodes),
            "edge_count": sum(len(edges) for edges in graph_out_edges.values()),
            "node_types": [{"name": name, "count": count} for name, count in node_types.most_common()],
            "edge_types": [{"name": name, "count": count} for name, count in edge_types.most_common()],
        }

    if hasattr(graph_store, "driver"):
        try:
            with graph_store.driver.session(database=graph_store.config.neo4j_database) as session:
                node_total = session.run("MATCH (n:LegalNode) RETURN count(n) AS count").single()["count"]
                edge_total = session.run("MATCH (:LegalNode)-[r]->(:LegalNode) RETURN count(r) AS count").single()["count"]
                node_type_rows = session.run(
                    """
                    MATCH (n:LegalNode)
                    RETURN coalesce(n.type, 'unknown') AS name, count(n) AS count
                    ORDER BY count DESC
                    """
                )
                edge_type_rows = session.run(
                    """
                    MATCH (:LegalNode)-[r]->(:LegalNode)
                    RETURN type(r) AS name, count(r) AS count
                    ORDER BY count DESC
                    """
                )
                return {
                    "node_count": int(node_total or 0),
                    "edge_count": int(edge_total or 0),
                    "node_types": [{"name": row["name"], "count": row["count"]} for row in node_type_rows],
                    "edge_types": [{"name": row["name"], "count": row["count"]} for row in edge_type_rows],
                }
        except Exception as exc:
            logger.warning("Could not read graph stats: %s", exc)

    return {"node_count": 0, "edge_count": 0, "node_types": [], "edge_types": []}


def _collect_memory_graph_edges(graph_store: Any, node_ids: set[str]) -> List[Dict[str, Any]]:
    edges: List[Dict[str, Any]] = []
    seen_edges = set()
    for source_id in node_ids:
        for edge in graph_store.out_edges.get(source_id, []):
            targets: List[str] = []
            target = edge.get("target")
            if target in node_ids:
                targets.append(target)
            elif edge.get("target_ref") and hasattr(graph_store, "_resolve_target_ref"):
                targets.extend(
                    target_id
                    for target_id in graph_store._resolve_target_ref(str(edge["target_ref"]), limit=6)
                    if target_id in node_ids
                )
            for target_id in targets:
                key = (source_id, target_id, edge.get("type"), edge.get("raw"))
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                edges.append({
                    "source": source_id,
                    "target": target_id,
                    "type": edge.get("type") or "RELATED",
                    "raw": edge.get("raw") or "",
                    "target_ref": edge.get("target_ref") or "",
                })
    return edges


def _graph_trace(rag: LegalGraphRAG, docs: List[Dict[str, Any]], *, depth: int = 3, max_nodes: int = 70) -> Dict[str, Any]:
    graph_store = rag.graph_store
    if not docs or not getattr(graph_store, "loaded", False):
        return {"seed_node_ids": [], "nodes": [], "edges": [], "relation_counts": {}, "node_type_counts": {}}

    seed_ids = graph_store.lookup_record_nodes(docs)
    if not seed_ids:
        seed_ids = [
            str(doc.get("source_chunk_id") or doc.get("id"))
            for doc in docs
            if doc.get("source_chunk_id") or doc.get("id")
        ]
    seed_ids = list(dict.fromkeys(seed_ids))[:12]
    expanded = graph_store.expand(seed_ids, depth=max(1, min(int(depth), 5)), max_nodes=max_nodes)
    if hasattr(graph_store, "same_ref_context"):
        expanded.extend(graph_store.same_ref_context(seed_ids, max_nodes=max_nodes // 2, per_seed=16))

    by_id: Dict[str, Dict[str, Any]] = {}
    for node in expanded:
        node_id = node.get("id")
        if node_id and node_id not in by_id:
            by_id[node_id] = node
    node_ids = set(by_id)

    edges: List[Dict[str, Any]] = []
    if hasattr(graph_store, "out_edges"):
        edges.extend(_collect_memory_graph_edges(graph_store, node_ids))
    elif hasattr(graph_store, "driver"):
        edges.extend(_neo4j_edges_between(graph_store, node_ids, limit=140))

    node_type_counts = Counter(str(node.get("type") or "unknown") for node in by_id.values())
    relation_counts = Counter(str(edge.get("type") or "RELATED") for edge in edges)
    return {
        "seed_node_ids": seed_ids,
        "nodes": [_node_payload(node) for node in by_id.values()],
        "edges": edges[:140],
        "relation_counts": dict(relation_counts),
        "node_type_counts": dict(node_type_counts),
        "backend": type(graph_store).__name__,
    }


def _maybe_graph_trace(rag: LegalGraphRAG, docs: List[Dict[str, Any]], *, depth: int = 3, max_nodes: int = 70) -> Dict[str, Any] | None:
    if not _env_bool("RAG_INCLUDE_GRAPH_TRACE", False):
        return None
    return _graph_trace(rag, docs, depth=depth, max_nodes=max_nodes)


def _matches_source_filters(
    record: Dict[str, Any],
    *,
    document: str = "",
    article: str = "",
    clause: str = "",
    point: str = "",
    modality: str = "",
    has_penalty: bool = False,
    has_sign: bool = False,
    has_table: bool = False,
    has_procedure: bool = False,
) -> bool:
    ref = record.get("legal_reference") or {}
    meta = record.get("rag_metadata") or {}
    doc = str(record.get("doc_name") or ref.get("document") or meta.get("doc") or "")
    if document and doc != document:
        return False
    if article and ascii_lower(str(ref.get("article") or "")) != ascii_lower(article):
        return False
    if clause and ascii_lower(str(ref.get("clause") or "")) != ascii_lower(clause):
        return False
    if point and ascii_lower(str(ref.get("point") or "")) != ascii_lower(point):
        return False
    if modality and str(record.get("rag_modality") or "text") != modality:
        return False
    if has_penalty and not (meta.get("has_penalty") or record.get("penalties")):
        return False
    if has_sign and not meta.get("has_sign"):
        return False
    if has_table and not meta.get("has_table"):
        return False
    return not (has_procedure and not meta.get("has_procedure"))


def _dedupe_records(records: List[Dict[str, Any]], *, limit: int) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen = set()
    for record in records:
        key = record.get("source_chunk_id") or record.get("id") or json.dumps(record.get("legal_reference") or {}, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(record)
        if len(deduped) >= limit:
            break
    return deduped


def _claim_tokens(text: str) -> set[str]:
    stopwords = {
        "theo", "cua", "va", "hoac", "neu", "thi", "la", "co", "duoc", "khong",
        "trong", "voi", "cho", "nguoi", "dieu", "khien", "phuong", "tien",
    }
    return {tok for tok in re.findall(r"[a-z0-9đ]+", ascii_lower(text)) if len(tok) >= 3 and tok not in stopwords}


def _extract_claims(answer: str, *, limit: int = 24) -> List[str]:
    claims: List[str] = []
    for raw_line in (answer or "").splitlines():
        line = re.sub(r"^\s*(?:[-*+]|\d+[\.)])\s*", "", raw_line).strip()
        line = re.sub(r"^\|?[-:\s|]+$", "", line).strip()
        if not line or len(line) < 28:
            continue
        if line.startswith("#") or set(line) <= {"|", "-", " "}:
            continue
        if "|" in line and len(line.split("|")) >= 3:
            cells = [cell.strip() for cell in line.split("|") if cell.strip()]
            for cell in cells:
                if len(cell) >= 28:
                    claims.append(cell)
        else:
            claims.append(line)
        if len(claims) >= limit:
            break
    return list(dict.fromkeys(claims))[:limit]


def _verify_claims(answer: str, records: List[Dict[str, Any]], *, claim_limit: int = 24) -> Dict[str, Any]:
    claims = _extract_claims(answer, limit=claim_limit)
    prepared = [(record, _claim_tokens(source_text(record))) for record in records]
    out = []
    for claim in claims:
        tokens = _claim_tokens(claim)
        ranked = []
        for record, source_tokens in prepared:
            if not tokens or not source_tokens:
                continue
            overlap = tokens & source_tokens
            score = len(overlap) / max(1, len(tokens))
            if score <= 0:
                continue
            ranked.append((score, len(overlap), record))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best_score = ranked[0][0] if ranked else 0.0
        status = "supported" if best_score >= 0.24 else ("weak" if best_score >= 0.12 else "needs_review")
        out.append({
            "claim": claim,
            "status": status,
            "score": round(best_score, 3),
            "supports": [_record_payload(record, text_limit=700) for _score, _overlap, record in ranked[:3]],
        })
    return {
        "claim_count": len(out),
        "supported_count": sum(1 for item in out if item["status"] == "supported"),
        "weak_count": sum(1 for item in out if item["status"] == "weak"),
        "needs_review_count": sum(1 for item in out if item["status"] == "needs_review"),
        "claims": out,
    }


def _auto_claim_verification(answer: str, records: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    if not _env_bool("RAG_AUTO_VERIFY_CLAIMS", True) or not answer or not records:
        return None
    claim_limit = _env_int("RAG_AUTO_VERIFY_MAX_CLAIMS", 18, minimum=4, maximum=40)
    try:
        return _verify_claims(answer, records, claim_limit=claim_limit)
    except Exception as exc:
        logger.warning("Automatic claim verification failed: %s", exc)
        return None


def _build_slot_coverage(
    slot_results: List[Dict[str, Any]],
    slots: List[Dict[str, Any]],
    records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if slot_results:
        return [
            {
                "slot_id": (item.get("slot") or {}).get("id") or "",
                "facet": (item.get("slot") or {}).get("facet") or "general",
                "query": (item.get("slot") or {}).get("query") or "",
                "reason": (item.get("slot") or {}).get("reason") or "",
                "status": item.get("status") or "unknown",
                "record_count": int(item.get("record_count") or 0),
                "image_count": len(item.get("images") or []),
                "error": item.get("error") or "",
            }
            for item in slot_results[:18]
        ]

    by_facet = Counter(
        str(record.get("retrieval_slot_facet") or record.get("rag_modality") or "general")
        for record in records
    )
    coverage: List[Dict[str, Any]] = []
    for idx, slot in enumerate(slots[:18], start=1):
        facet = str(slot.get("facet") or "general")
        count = int(by_facet.get(facet, 0))
        if count:
            status = "hit"
        elif records:
            count = len(records)
            status = "retrieved_direct"
        else:
            status = "not_traced"
        coverage.append({
            "slot_id": slot.get("id") or f"slot_{idx}",
            "facet": facet,
            "query": slot.get("query") or "",
            "reason": slot.get("reason") or "",
            "status": status,
            "record_count": count,
            "image_count": 0,
            "error": "",
        })
    return coverage


def _build_verification_summary(verification: Dict[str, Any] | None) -> Dict[str, Any] | None:
    if not verification:
        return None
    return {
        "claim_count": verification.get("claim_count", 0),
        "supported_count": verification.get("supported_count", 0),
        "weak_count": verification.get("weak_count", 0),
        "needs_review_count": verification.get("needs_review_count", 0),
    }


def _build_trace_steps(
    *,
    facets: List[str],
    analysis: Dict[str, Any],
    slot_count: int,
    record_count: int,
    reference_count: int,
    image_count: int,
    verification_summary: Dict[str, Any] | None,
) -> List[Dict[str, str]]:
    facet_label = ", ".join(facets) if facets else str(analysis.get("intent", "general"))
    verify_text = (
        f"Kiểm chứng lexical {verification_summary['claim_count']} kết luận; "
        f"{verification_summary['supported_count']} mạnh, {verification_summary['weak_count']} yếu, "
        f"{verification_summary['needs_review_count']} cần rà soát."
        if verification_summary
        else "Đã tổng hợp câu trả lời từ các nguồn đã retrieve."
    )
    return [
        {"name": "Phân tích câu hỏi", "summary": f"Nhận diện {len(facets) or 1} nhóm vấn đề: {facet_label}."},
        {"name": "Tách nhánh truy vấn", "summary": f"Tạo {slot_count or 1} câu hỏi con bắt buộc/ưu tiên để truy xuất riêng."},
        {"name": "Truy xuất căn cứ", "summary": f"Thu được {record_count} nguồn, {reference_count} căn cứ pháp lý duy nhất và {image_count} ảnh nguồn."},
        {"name": "Tổng hợp và kiểm chứng", "summary": verify_text},
    ]


def _answer_trace(
    *,
    query: str,
    result: Dict[str, Any],
    analysis: Dict[str, Any] | None,
    records: List[Dict[str, Any]],
    verification: Dict[str, Any] | None,
) -> Dict[str, Any] | None:
    if not _env_bool("RAG_INCLUDE_ANSWER_TRACE", True):
        return None

    analysis = analysis or {}
    metadata = result.get("metadata") or {}
    slot_results = metadata.get("slot_results") or result.get("sequential_results") or []
    plan_subquestions = (analysis.get("plan") or {}).get("subquestions") or []
    slots = result.get("slots") or metadata.get("slots") or analysis.get("evidence_slots") or plan_subquestions
    facets = analysis.get("facets") or []

    coverage = _build_slot_coverage(slot_results, slots, records)
    references = list(dict.fromkeys(ref for ref in (format_reference(r) for r in records[:30]) if ref))
    image_count = len(_context_images(records, limit=_api_image_limit()))
    verification_summary = _build_verification_summary(verification)
    miss_count = sum(1 for item in coverage if item.get("status") in {"miss", "error", "not_traced"})
    slot_count = len(slots) or len(coverage)
    steps = _build_trace_steps(
        facets=facets,
        analysis=analysis,
        slot_count=slot_count,
        record_count=len(records),
        reference_count=len(references),
        image_count=image_count,
        verification_summary=verification_summary,
    )
    return {
        "query": query,
        "route": metadata.get("route") or ("sequential" if metadata.get("sequential") else "direct"),
        "sequential": bool(metadata.get("sequential")),
        "plan_source": metadata.get("plan_source") or (analysis.get("plan") or {}).get("plan_source") or analysis.get("decomposition_source"),
        "difficulty": analysis.get("difficulty"),
        "difficulty_label": analysis.get("difficulty_label"),
        "facets": facets,
        "slot_count": slot_count,
        "retrieved_context_count": len(records),
        "reference_count": len(references),
        "image_count": image_count,
        "coverage": coverage,
        "missing_or_weak_branch_count": miss_count,
        "verification": verification_summary,
        "verification_details": (verification or {}).get("claims", [])[:8] if verification else [],
        "steps": steps,
    }
