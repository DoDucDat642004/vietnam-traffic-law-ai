import logging
import os
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from src.rag.legal_document_lookup import LegalDocumentLookup
from src.rag.legal_utils import (
    ascii_lower,
    format_reference,
    infer_entity_scope,
    merge_record_assets,
    normalized_legal_reference,
    source_text,
)
from src.rag.query_classifiers import vehicle_scope
from src.rag.query_planner import QueryPlan
from src.rag.rag_environment import _env_bool, _env_int
from src.rag.reranker_backends import make_reranker

logger = logging.getLogger("LegalRanker")


VEHICLE_ARTICLES = {
    "car": {"6", "13"},
    "motorbike": {"7", "14"},
    "specialized": {"8", "15"},
    "bicycle": {"9"},
    "pedestrian": {"10"},
}
VEHICLE_SCOPED_ARTICLES = set().union(*VEHICLE_ARTICLES.values())
VEHICLE_RULE_ARTICLES = {
    "car": {"6"},
    "motorbike": {"7"},
    "specialized": {"8"},
    "bicycle": {"9"},
    "pedestrian": {"10"},
}
_VEHICLE_ENTITY_SCOPES = {"car", "motorbike", "specialized", "bicycle", "pedestrian"}
_DETERMINISTIC_STRUCTURED_REASONS = {
    "document_overview_route",
    "legal_detail_route",
    "aggregation_route",
    "topic_license_points_total",
    "topic_statutory_fine_cap",
}
LEXICAL_STOPWORDS = {
    "anh", "bao", "bi", "bo", "cac", "can", "cho", "co", "cua", "duoc", "doi", "hoi",
    "khi", "la", "lam", "muc", "nao", "neu", "nguoi", "nhung", "phai", "quy", "ra",
    "sao", "the", "theo", "thi", "trong", "tu", "van", "ve", "voi", "xu", "ly",
    "dieu", "khoan", "diem", "nghi", "dinh", "thong", "luat", "phat", "tien",
}


class LegalRanker:
    """Scale-invariant Reciprocal Rank Fusion (RRF), entity-scope alignment, reranking, and dedupe."""

    VEHICLE_ARTICLES = VEHICLE_ARTICLES
    VEHICLE_SCOPED_ARTICLES = VEHICLE_SCOPED_ARTICLES
    VEHICLE_RULE_ARTICLES = VEHICLE_RULE_ARTICLES
    LEXICAL_STOPWORDS = LEXICAL_STOPWORDS

    def __init__(
        self,
        vector_store: Any,
        document_lookup: LegalDocumentLookup,
        *,
        behavior_search_specs: Callable[[str], List[Tuple[str, List[str]]]],
        focused_behavior_text: Callable[[str], str],
        reranker_model: str = "",
        use_reranker: bool = True,
    ):
        self.vector_store = vector_store
        self.document_lookup = document_lookup
        self._behavior_search_specs_cb = behavior_search_specs
        self._focused_behavior_text_cb = focused_behavior_text
        self.use_reranker = bool(use_reranker)
        self.reranker = None
        self._reranker_unavailable = False
        self.reranker_model_name = reranker_model or os.getenv("RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
        self._reranker_lock = threading.Lock()
        self._lexical_index: Optional[Dict[str, List[int]]] = None
        self._lexical_records: List[Dict[str, Any]] = []

        if self.use_reranker and self._env_bool("RAG_EAGER_LOAD_RERANKER", False):
            self._ensure_reranker()

    def _behavior_search_specs(self, qa: str) -> List[Tuple[str, List[str]]]:
        return self._behavior_search_specs_cb(qa)

    def _focused_behavior_text(self, query: str) -> str:
        return self._focused_behavior_text_cb(query)

    _env_int = staticmethod(_env_int)
    _env_bool = staticmethod(_env_bool)

    def _vehicle_scope_boost(self, query: str, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Aligns candidates with index-time entity_scope (boosting matches, demoting conflicting vehicle scopes)."""
        scope = self._vehicle_scope(query)
        if not scope:
            return records

        for r in records:
            entity_scope = infer_entity_scope(r)
            if entity_scope == scope:
                r["retrieval_score"] = float(r.get("retrieval_score") or 0) + 2.0
                r["retrieval_reasons"] = sorted(set(r.get("retrieval_reasons", []) + ["vehicle_scope_boost"]))
            elif entity_scope in _VEHICLE_ENTITY_SCOPES and entity_scope != scope:
                r["retrieval_score"] = float(r.get("retrieval_score") or 0) * 0.25
                r["retrieval_reasons"] = sorted(set(r.get("retrieval_reasons", []) + ["vehicle_scope_mismatch"]))
        return records

    _vehicle_scope = staticmethod(vehicle_scope)

    def _definition_terms(self, query: str) -> List[str]:
        qa = self._query_core_text(query)
        patterns = [
            r"(.+?)\s+la\s+gi\b",
            r"khai niem\s+(.+)",
            r"dinh nghia\s+(.+)",
            r"(.+?)\s+duoc hieu la gi\b",
        ]
        terms: List[str] = []
        for pattern in patterns:
            match = re.search(pattern, qa)
            if match:
                term = re.sub(r"\b(?:the nao|trong luat|theo luat|quy dinh)\b", "", match.group(1)).strip(" ?.,;:")
                if 2 <= len(term) <= 80:
                    terms.append(term)
        return list(dict.fromkeys(terms))

    def _deterministic_definition_matches(self, terms: List[str]) -> List[Dict[str, Any]]:
        if not terms:
            return []
        matches: List[Dict[str, Any]] = []
        for meta in self.indexed_records():
            text = meta["source_norm"]
            if not any(term in text for term in terms):
                continue
            if not any(marker in text for marker in ["giai thich tu ngu", "duoc hieu la", "bao gom", "khai niem", "dinh nghia"]):
                continue
            item = dict(meta["record"])
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + 3.0
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + ["deterministic_definition_match"]))
            matches.append(item)
            if len(matches) >= 80:
                break
        return matches


    def _lexical_evidence_matches(self, query: str, *, limit: int) -> List[Dict[str, Any]]:
        scoped_docs = set(self.document_lookup._query_document_scope(query))
        if not scoped_docs:
            return []
        self._ensure_lexical_index()
        core = self._query_core_text(query)
        query_tokens = self._lexical_tokens(core)
        if not query_tokens:
            return []
        candidate_counts: Dict[int, int] = {}
        for token in set(query_tokens):
            for idx in (self._lexical_index or {}).get(token, []):
                meta = self._lexical_records[idx]
                if meta.get("doc") not in scoped_docs:
                    continue
                candidate_counts[idx] = candidate_counts.get(idx, 0) + 1
        if not candidate_counts:
            return []

        shortlist = sorted(candidate_counts, key=lambda idx: candidate_counts[idx], reverse=True)[:max(limit * 5, 80)]
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for idx in shortlist:
            meta = self._lexical_records[idx]
            record = meta["record"]
            score = self._lexical_match_score_from_parts(core, query_tokens, meta["text"], record, text_tokens=meta["tokens"])
            if score < 1.6:
                continue
            item = dict(record)
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + min(7.0, 1.5 + score)
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + ["lexical_evidence_match"]))
            scored.append((score, item))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item for _score, item in scored[:limit]]

    def _record_text_for_matching(self, record: Dict[str, Any]) -> str:
        parts = [
            source_text(record),
            str(record.get("rag_text") or ""),
            str(record.get("qa_context") or ""),
            str(record.get("semantic_context") or ""),
        ]
        table = record.get("table")
        if isinstance(table, dict):
            for value in table.values():
                if isinstance(value, list):
                    parts.append(" ".join(str(item or "") for item in value))
                else:
                    parts.append(str(value or ""))
        return " ".join(part for part in parts if part)

    def indexed_records(self) -> List[Dict[str, Any]]:
        self._ensure_lexical_index()
        return self._lexical_records

    def _ensure_lexical_index(self) -> None:
        if self._lexical_index is not None and len(self._lexical_records) == len(self.vector_store.records):
            return
        index: Dict[str, List[int]] = {}
        records_meta: List[Dict[str, Any]] = []
        norm_cache: Dict[str, str] = {}
        token_cache: Dict[str, Set[str]] = {}
        doc_norm_cache: Dict[str, str] = {}

        def _cached_lower(raw: str) -> str:
            if not raw:
                return ""
            hit = norm_cache.get(raw)
            if hit is None:
                hit = ascii_lower(raw)
                if len(norm_cache) < 16384:
                    norm_cache[raw] = hit
            return hit

        for idx, record in enumerate(self.vector_store.records):
            ref = normalized_legal_reference(record)
            doc = ref.get("document") or record.get("doc_name") or ""
            doc_norm = doc_norm_cache.get(doc)
            if doc_norm is None:
                doc_norm = ascii_lower(doc)
                doc_norm_cache[doc] = doc_norm
            raw_full = self._record_text_for_matching(record)
            text = _cached_lower(raw_full)
            tokens = token_cache.get(raw_full)
            if tokens is None:
                tokens = set(self._lexical_tokens(text, already_lower=True))
                if len(token_cache) < 16384:
                    token_cache[raw_full] = tokens
            records_meta.append({
                "record": record,
                "doc": doc,
                "doc_norm": doc_norm,
                "article": str(ref.get("article") or ""),
                "modality": str(record.get("rag_modality") or "text"),
                "source_norm": _cached_lower(source_text(record)),
                "text": text,
                "tokens": tokens,
            })
            for token in tokens:
                index.setdefault(token, []).append(idx)
        self._lexical_records = records_meta
        self._lexical_index = index

    def _query_core_text(self, query: str) -> str:
        qa = ascii_lower(self._focused_behavior_text(query))
        qa = re.sub(r"^trong\s+[^,]{3,180},\s*", " ", qa)
        qa = re.sub(r"\b(?:tra cuu|can cu|lien quan den|cau hoi goc|ngu canh cau hoi goc)\b", " ", qa)
        qa = re.sub(r"\s+", " ", qa).strip()
        return qa

    def _lexical_tokens(self, text: str, *, already_lower: bool = False) -> List[str]:
        lowered = text if already_lower else ascii_lower(text)
        tokens = re.findall(r"[a-z0-9]+", lowered)
        return [
            token
            for token in tokens
            if (len(token) >= 3 or any(ch.isdigit() for ch in token)) and token not in self.LEXICAL_STOPWORDS
        ]

    def _lexical_match_score(self, query: str, record: Dict[str, Any]) -> float:
        core = self._query_core_text(query)
        if not core:
            return 0.0
        text = ascii_lower(self._record_text_for_matching(record))
        if not text:
            return 0.0
        query_tokens = self._lexical_tokens(core)
        if not query_tokens:
            return 0.0
        return self._lexical_match_score_from_parts(core, query_tokens, text, record)

    def _lexical_match_score_from_parts(
        self,
        core: str,
        query_tokens: List[str],
        text: str,
        record: Dict[str, Any],
        *,
        text_tokens: Optional[Set[str]] = None,
    ) -> float:
        token_set = set(query_tokens)
        record_tokens = text_tokens if text_tokens is not None else set(self._lexical_tokens(text))
        overlap = token_set & record_tokens
        score = min(2.4, len(overlap) * 0.22)
        if token_set:
            score += min(1.2, (len(overlap) / len(token_set)) * 1.8)

        compact_text = re.sub(r"\s+", " ", text)
        for size, weight, cap in [(5, 0.9, 1.8), (4, 0.7, 1.8), (3, 0.48, 1.6), (2, 0.22, 1.0)]:
            hits = 0
            for idx in range(max(0, len(query_tokens) - size + 1)):
                phrase = " ".join(query_tokens[idx:idx + size])
                if phrase and phrase in compact_text:
                    hits += 1
            score += min(cap, hits * weight)

        number_hits = 0
        for raw in re.findall(r"\d+(?:[.,]\d+)*", core):
            value = raw.replace(",", ".")
            if value and (value in compact_text or raw in compact_text):
                number_hits += 1
        score += min(1.6, number_hits * 0.45)

        ref = normalized_legal_reference(record)
        article = str(ref.get("article") or "")
        clause = str(ref.get("clause") or "")
        point = ascii_lower(str(ref.get("point") or ""))
        if article and re.search(rf"\bdieu\s+{re.escape(article)}\b", core):
            score += 0.8
        if clause and re.search(rf"\bkhoan\s+{re.escape(clause)}\b", core):
            score += 0.55
        if point and re.search(rf"\bdiem\s+{re.escape(point)}\b", core):
            score += 0.55
        return score

    def _rrf_rank_map(self, indexed_values: List[Tuple[int, float]]) -> Dict[int, int]:
        """Assigns 1-based ordinal ranks to positive signal values."""
        positives = [(idx, val) for idx, val in indexed_values if val > 0.0]
        positives.sort(key=lambda item: item[1], reverse=True)
        return {idx: rank for rank, (idx, _val) in enumerate(positives, start=1)}

    _BROAD_ARTICLE_PREFIX_REASONS = frozenset({
        "known_ref_motorbike_penalty",
        "known_ref_speed_penalty_car",
        "known_ref_speed_penalty_motorbike",
        "known_ref_speed_penalty_specialized",
        "known_ref_vehicle_owner_penalty",
        "vehicle_article_prefix",
    })

    @classmethod
    def _is_curated_anchor_reason(cls, reason: str) -> bool:
        if reason in cls._BROAD_ARTICLE_PREFIX_REASONS:
            return False
        return reason.startswith((
            "known_ref_",
            "known_chunk_",
            "topic_",
            "behavior_anchor:",
            "behavior_clause_context:",
            "deterministic_definition_match",
        )) or reason in {"exact_legal_ref", "exact_sign_code", "sign_catalog"}

    @classmethod
    def _is_primary_pool_seed(cls, record: Dict[str, Any]) -> bool:
        for reason in (record.get("retrieval_reasons") or []):
            r = str(reason)
            if cls._is_curated_anchor_reason(r) or r in _DETERMINISTIC_STRUCTURED_REASONS:
                return True
            if r in {
                "bm25",
                "vector",
                "qdrant_vector",
                "table_match",
                "table_route",
                "sign_catalog",
                "traffic_sign_catalog",
                "traffic_sign_support",
                "lexical_evidence_match",
            }:
                return True
        return False

    def _rerank(self, query: str, candidates: List[Dict[str, Any]], limit: int, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        """Scale-invariant Reciprocal Rank Fusion (RRF) over retrieval, anchor, lexical, graph, and reranker signals."""
        if not candidates:
            return []
        rrf_k = 60.0
        lexical_limit = self._env_int("RAG_LEXICAL_RERANK_LIMIT", 128, minimum=32, maximum=512)
        base_ranked = sorted(
            candidates,
            key=lambda r: (
                1 if self._is_primary_pool_seed(r) else 0,
                max(
                    float(r.get("base_retrieval_score") or 0.0),
                    float(r.get("retrieval_score") or 0.0),
                ),
            ),
            reverse=True,
        )
        pool = base_ranked[:lexical_limit]
        tail = base_ranked[lexical_limit:]

        retrieval_signals: List[Tuple[int, float]] = []
        anchor_signals: List[Tuple[int, float]] = []
        lexical_signals: List[Tuple[int, float]] = []
        graph_signals: List[Tuple[int, float]] = []
        for idx, record in enumerate(pool):
            reasons = record.get("retrieval_reasons") or []
            # Keep retrieval_signals strictly for retrieval-engine scores (BM25/vector/table/sign);
            # lexical_evidence_match uses rank_lexical and broad article prefixes must not invert BM25.
            base_score = float(record.get("base_retrieval_score") or 0.0)
            if base_score <= 0.0 and any(
                reason in {
                    "bm25",
                    "vector",
                    "qdrant_vector",
                    "table_match",
                    "sign_catalog",
                    "traffic_sign_catalog",
                    "traffic_sign_support",
                }
                for reason in reasons
            ):
                base_score = float(record.get("retrieval_score") or 0.0)
            retrieval_signals.append((idx, base_score))

            if any(self._is_curated_anchor_reason(str(reason)) for reason in reasons):
                anchor_signals.append((idx, max(float(record.get("retrieval_score") or 0.0), 1.0)))

            lex_score = self._lexical_match_score(query, record)
            record["lexical_score"] = lex_score
            lexical_signals.append((idx, lex_score))

            if "graph_expand" in reasons:
                graph_cost = float(record.get("graph_cost") or record.get("graph_distance") or 1.0)
                graph_signals.append((idx, 1.0 / (1.0 + max(0.0, graph_cost))))

        rank_retrieval = self._rrf_rank_map(retrieval_signals)
        rank_anchor = self._rrf_rank_map(anchor_signals)
        rank_lexical = self._rrf_rank_map(lexical_signals)
        rank_graph = self._rrf_rank_map(graph_signals)

        scope = self._vehicle_scope(query)
        explicit_docs = set(self.document_lookup._matching_documents(query))

        for idx, record in enumerate(pool):
            rrf = 0.0
            if idx in rank_retrieval:
                rrf += 1.4 / (rrf_k + rank_retrieval[idx])
            if idx in rank_anchor:
                rrf += 1.8 / (rrf_k + rank_anchor[idx])
            if idx in rank_lexical:
                rrf += 1.2 / (rrf_k + rank_lexical[idx])
            if idx in rank_graph:
                rrf += 0.25 / (rrf_k + rank_graph[idx])

            reasons_list = [str(r) for r in (record.get("retrieval_reasons") or [])]
            reasons = set(reasons_list)
            has_curated_anchor = idx in rank_anchor

            # Deterministic structured / curated-anchor priority (applied BEFORE statute/vehicle scope multipliers)
            if reasons & _DETERMINISTIC_STRUCTURED_REASONS:
                rrf += 1.0
            elif has_curated_anchor:
                rrf += 0.05

            # Index-time entity_scope alignment (single explicit vehicle demotes conflicting NĐ 168 vehicle articles)
            entity_scope = infer_entity_scope(record)
            if scope:
                if entity_scope == scope:
                    rrf *= 1.25
                elif entity_scope in _VEHICLE_ENTITY_SCOPES and entity_scope != scope and not has_curated_anchor:
                    rrf *= 0.25

            # Explicit document alignment when the user names a statute
            if explicit_docs:
                ref = normalized_legal_reference(record)
                doc_name = str(record.get("doc_name") or ref.get("document") or "")
                if doc_name in explicit_docs:
                    rrf *= 1.35
                elif doc_name:
                    rrf *= 0.20

            record["rrf_score"] = rrf
            record["retrieval_rank_score"] = round(rrf * 1000.0, 4)

        for record in tail:
            record["rrf_score"] = 0.0
            record["retrieval_rank_score"] = 0.0

        ranked = sorted(pool + tail, key=lambda r: float(r.get("retrieval_rank_score") or 0.0), reverse=True)
        if not self._should_model_rerank(query, ranked, plan):
            return ranked[:limit]
        if self.reranker is None and not self._ensure_reranker():
            return ranked[:limit]

        model_limit = self._env_int("RAG_MODEL_RERANK_LIMIT", 12, minimum=4, maximum=128)
        model_pool = ranked[:model_limit]
        pairs = [(query, self._rerank_text(record)) for record in model_pool]
        try:
            with self._reranker_lock:
                raw_scores = self.reranker.predict(pairs)
            scores = [float(score) for score in raw_scores]
        except Exception as exc:
            logger.warning("Model rerank failed; keeping RRF ranking: %s", exc)
            return ranked[:limit]

        if scores:
            rerank_order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            rerank_ranks = {i: rank for rank, i in enumerate(rerank_order, start=1)}
            for i, (record, score) in enumerate(zip(model_pool, scores)):
                record["reranker_score"] = score
                rrf = float(record.get("rrf_score") or 0.0) + (1.5 / (rrf_k + rerank_ranks[i]))
                record["rrf_score"] = rrf
                record["retrieval_rank_score"] = round(rrf * 1000.0, 4)
                record["retrieval_reasons"] = sorted(set(record.get("retrieval_reasons", []) + ["model_rerank"]))
        return sorted(model_pool + ranked[model_limit:], key=lambda r: float(r.get("retrieval_rank_score") or 0.0), reverse=True)[:limit]

    def _ensure_reranker(self) -> bool:
        if not getattr(self, "use_reranker", True) or getattr(self, "_reranker_unavailable", False):
            return False
        if self.reranker is not None:
            return True
        with self._reranker_lock:
            if self.reranker is not None:
                return True
            if getattr(self, "_reranker_unavailable", False):
                return False
            try:
                self.reranker = make_reranker(self.reranker_model_name)
                logger.info("Reranker loaded conditionally: %s", type(self.reranker).__name__)
                return True
            except Exception as exc:
                self._reranker_unavailable = True
                logger.warning("Conditional reranker unavailable: %s", exc)
                return False

    def _should_model_rerank(self, query: str, ranked: List[Dict[str, Any]], plan: Optional[QueryPlan]) -> bool:
        if not getattr(self, "use_reranker", True) or getattr(self, "_reranker_unavailable", False) or not ranked:
            return False
        if self._env_bool("RAG_ENABLE_RERANKER", False):
            return True
        if not self._env_bool("RAG_ENABLE_RERANKER_FOR_HARD", True):
            return False

        filters = getattr(plan, "filters", {}) if plan is not None else {}
        if not isinstance(filters, dict):
            filters = {}
        difficulty = str(filters.get("_adaptive_difficulty") or "").lower()
        try:
            score = int(filters.get("_adaptive_difficulty_score") or 0)
        except (ValueError, TypeError):
            score = 0
        facets = {str(facet) for facet in (filters.get("_adaptive_facets") or [])}
        if difficulty == "hard" or score >= self._env_int("RAG_RERANK_MIN_DIFFICULTY_SCORE", 5, minimum=3, maximum=12):
            return True
        if difficulty or score or facets:
            return False

        qa = ascii_lower(query)
        if facets & {"scenario", "aggregation", "legal_detail", "document_overview", "source_image", "table"}:
            return True
        if len(query.split()) >= self._env_int("RAG_RERANK_MIN_WORDS", 28, minimum=12, maximum=80):
            return True
        if len(self._behavior_search_specs(ascii_lower(self._focused_behavior_text(query)))) >= 2:
            return True
        return bool(self.document_lookup._looks_like_penalty_query(query) and not self._vehicle_scope(query) and any(term in qa for term in ["xe", "phuong tien", "chay", "toc do", "bien", "p127", "p.127", "tat ca", "toan bo"]))

    def _rerank_text(self, record: Dict[str, Any]) -> str:
        chunks = [
            format_reference(record),
            source_text(record),
            str(record.get("qa_context") or ""),
            str(record.get("semantic_context") or ""),
            str(record.get("rag_text") or ""),
        ]
        text = "\n".join(chunk for chunk in chunks if chunk)
        max_chars = self._env_int("RAG_RERANK_TEXT_MAX_CHARS", 1800, minimum=400, maximum=6000)
        return text[:max_chars]

    def _dedupe(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Ensures unique legal chunks in the final set."""
        seen = set()
        out = []
        by_key: Dict[str, Dict[str, Any]] = {}
        for r in records:
            ref = normalized_legal_reference(r)
            text_key = ascii_lower(source_text(r)[:360])[:240]
            rid = "|".join([
                str(r.get("doc_name") or ref.get("document") or ""),
                str(ref.get("article") or ""),
                str(ref.get("clause") or ""),
                str(ref.get("point") or ""),
                text_key,
            ])
            if not text_key:
                rid = r.get("source_chunk_id") or r.get("id") or rid
            if rid in seen:
                existing = by_key[rid]
                merge_record_assets(existing, r)
                existing["base_retrieval_score"] = max(
                    float(existing.get("base_retrieval_score") or 0),
                    float(r.get("base_retrieval_score") or 0),
                )
                existing["retrieval_score"] = max(
                    float(existing.get("retrieval_score") or 0),
                    float(r.get("retrieval_score") or 0),
                )
                existing["retrieval_reasons"] = sorted(set(existing.get("retrieval_reasons", []) + r.get("retrieval_reasons", [])))
            else:
                out.append(r)
                by_key[rid] = r
                seen.add(rid)
        return out
