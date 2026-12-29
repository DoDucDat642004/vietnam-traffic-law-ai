import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from src.rag.hybrid_vector_store import HybridLegalVectorStore
from src.rag.legal_graph_store import DeterministicLegalGraphStore
from src.rag.legal_utils import (
    SIGN_CODE_RE,
    ascii_lower,
    extract_explicit_legal_refs,
    looks_like_sign_query,
    looks_like_statutory_fine_cap_query,
    looks_like_table_query,
    normalize_sign_code,
    normalized_legal_reference,
    record_image_paths,
    source_text,
)
from src.rag.query_classifiers import looks_like_license_points_fact, vehicle_label
from src.rag.query_planner import LegalQueryPlanner, QueryIntent, QueryPlan
from src.rag.rag_environment import _env_bool, _env_int
from src.rag.structured_table_retriever import StructuredTableRetriever
from src.rag.traffic_sign_catalog import TrafficSignCatalog
from src.rag.topic_anchors import find_topic_anchors
from src.rag.source_chunk_anchors import SOURCE_CHUNK_ANCHORS
from src.rag.legal_reference_anchors import known_reference_specs
from src.rag.context_assembler import LegalContextAssembler
from src.rag.legal_document_lookup import LegalDocumentLookup
from src.rag.legal_aggregation import LegalAggregator
from src.rag.legal_ranking import (
    LEXICAL_STOPWORDS,
    VEHICLE_ARTICLES,
    VEHICLE_RULE_ARTICLES,
    VEHICLE_SCOPED_ARTICLES,
    LegalRanker,
)

logger = logging.getLogger("CustomLegalRetriever")

class CustomLegalRetriever:
    """
    Hybrid legal retriever with deterministic graph expansion.
    Balances precision (via rules) and recall (via semantic search).
    """

    VEHICLE_ARTICLES = VEHICLE_ARTICLES
    VEHICLE_SCOPED_ARTICLES = VEHICLE_SCOPED_ARTICLES
    VEHICLE_RULE_ARTICLES = VEHICLE_RULE_ARTICLES
    DOCUMENT_ALIASES = [
        (
            "Nghị định 168/2024/NĐ-CP",
            ["nghi dinh 168", "nghi dinh so 168", "nd 168", "168/2024", "168-2024"],
            ["Nghị định 168/2024/NĐ-CP"],
        ),
        (
            "Nghị định 336/2025/NĐ-CP",
            ["nghi dinh 336", "nghi dinh so 336", "nd 336", "336/2025", "336-2025"],
            ["Nghị định 336/2025/NĐ-CP"],
        ),
        (
            "Luật Đường bộ 2024",
            ["luat duong bo", "35/2024/qh15", "35-2024-qh15", "luat 35"],
            ["Luật Đường bộ 2024"],
        ),
        (
            "Luật Trật tự ATGT 2024",
            ["luat trat tu", "trat tu an toan giao thong", "36/2024/qh15", "36-2024-qh15", "luat 36"],
            ["Luật Trật tự ATGT 2024", "Luật Trật tự ATGT 2024 (Tiếp)"],
        ),
        (
            "QCVN 41:2024 (Thông tư 51/2024)",
            ["qcvn 41", "thong tu 51", "51/2024", "51-2024", "quy chuan 41", "quy chuan ve bao hieu duong bo", "quy chuan bbdb"],
            ["QCVN 41:2024 (Thông tư 51/2024)"],
        ),
        (
            "Thông tư 35/2024/TT-BGTVT",
            ["thong tu 35", "35/2024/tt-bgtvt", "35-2024-tt-bgtvt"],
            ["Thông tư 35/2024/TT-BGTVT"],
        ),
    ]
    LEXICAL_STOPWORDS = LEXICAL_STOPWORDS

    def __init__(
        self,
        vector_store: HybridLegalVectorStore,
        graph_store: DeterministicLegalGraphStore,
        *,
        reranker_model: str = "",
        use_reranker: bool = True,
    ):
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.sign_catalog = TrafficSignCatalog(vector_store.records)
        self.table_retriever = StructuredTableRetriever(vector_store.records)
        self.client = None
        self._reranker_model_init = reranker_model
        self._use_reranker_init = use_reranker
        self._document_lookup = LegalDocumentLookup(
            vector_store,
            records_by_ref_prefix=self._records_by_ref_prefix,
            sign_code_hints=self._sign_code_hints,
        )
        self._aggregator = LegalAggregator(vector_store, self._document_lookup)
        self._ranker = LegalRanker(
            vector_store,
            self._document_lookup,
            behavior_search_specs=self._behavior_search_specs,
            focused_behavior_text=self._focused_behavior_text,
            reranker_model=reranker_model,
            use_reranker=use_reranker,
        )
        self._context_assembler = LegalContextAssembler(vector_store)
        self.query_planner = LegalQueryPlanner()
        from src.rag.adaptive_query import AdaptiveQuestionAnalyzer
        self.adaptive_analyzer = AdaptiveQuestionAnalyzer()

    def retrieve(self, query: str, top_k: int = 8, expand_depth: int = 2) -> List[Dict[str, Any]]:
        """General hybrid retrieval flow."""
        plan = self.query_planner.rule_plan(query)
        intent = plan.intent
        if looks_like_statutory_fine_cap_query(query):
            return self._retrieve_statutory_fine_cap(query, top_k=top_k)
        aggregation_blocked = self.aggregator._blocks_aggregation_route(query)
        if (
            not aggregation_blocked
            and (self.aggregator._looks_like_aggregation_query(query) or intent == QueryIntent.AGGREGATION)
            and not self.aggregator._looks_like_authority_limit_query(query)
        ):
            return self.aggregator.retrieve_aggregation(query, top_k=top_k, expand_depth=expand_depth)
        if self.document_lookup._looks_like_document_overview_query(query) or intent == QueryIntent.DOCUMENT_OVERVIEW:
            return self.retrieve_document_overview(query, top_k=top_k, expand_depth=expand_depth)
        if self.document_lookup._looks_like_legal_detail_query(query) or intent == QueryIntent.LEGAL_DETAIL:
            return self.retrieve_legal_detail(query, top_k=top_k, expand_depth=expand_depth)
        if looks_like_table_query(query) or intent == QueryIntent.TABLE:
            return self.retrieve_table(query, top_k=top_k, expand_depth=expand_depth)
        if (looks_like_sign_query(query) or intent == QueryIntent.SIGN) and self.document_lookup._should_route_sign(query):
            return self.retrieve_sign(query, top_k=top_k, expand_depth=expand_depth)
        if intent == QueryIntent.SCENARIO or self._has_scenario_slot(plan):
            return self.retrieve_scenario(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if intent == QueryIntent.PENALTY or self.document_lookup._looks_like_penalty_query(query):
            return self.retrieve_penalty(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if intent == QueryIntent.PROCEDURE:
            return self.retrieve_procedure(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if intent == QueryIntent.DEFINITION:
            return self.retrieve_definition(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        if intent == QueryIntent.PRIORITY:
            return self.retrieve_priority(query, top_k=top_k, expand_depth=expand_depth, plan=plan)
        return self.retrieve_general(query, top_k=top_k, expand_depth=expand_depth, plan=plan)

    def _has_scenario_slot(self, plan: Optional[QueryPlan]) -> bool:
        return any((slot.get("facet") or "") == "scenario" for slot in (getattr(plan, "subquestions", None) or []))

    def retrieve_general(self, query: str, top_k: int = 8, expand_depth: int = 2, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        """Scale-invariant hybrid retrieval with deterministic anchors and post-ranking structural assembly."""
        effective_query = self._focused_query_with_context(query)
        user_query = self._user_authored_query_text(query)
        search_query = self._expand_query(effective_query)
        seed_records: List[Dict[str, Any]] = []

        seed_records.extend(self._exact_sign_matches(user_query))
        seed_records.extend(self._exact_ref_matches(user_query))
        seed_records.extend(self._known_legal_ref_matches(query))
        seed_records.extend(self._known_chunk_matches(query))
        topic_anchors = self._topic_anchor_matches(effective_query)
        if self.aggregator._looks_like_license_vehicle_mismatch_query(effective_query) and topic_anchors:
            ranked_mismatch = self.ranker._rerank(query, self.ranker._dedupe(topic_anchors), limit=top_k, plan=plan)
            return self.context_assembler.assemble(query, ranked_mismatch, max_total=max(top_k + 4, 12))
        seed_records.extend(topic_anchors)
        seed_records.extend(self.ranker._lexical_evidence_matches(search_query, limit=max(top_k * 2, 24)))

        vector_multiplier = self._env_int("RAG_VECTOR_SEARCH_MULTIPLIER", 3, minimum=1, maximum=6)
        seed_records.extend(self.vector_store.search(search_query, top_k=max(top_k * vector_multiplier, 16)))
        seed_records = self.ranker._dedupe(seed_records)

        expanded_records = self._graph_expand_records(seed_records, expand_depth=expand_depth, top_k=top_k)
        candidates = self.ranker._dedupe(seed_records + expanded_records)

        ranked = self.ranker._rerank(query, candidates, limit=top_k, plan=plan)
        return self.context_assembler.assemble(query, ranked, max_total=max(top_k + 4, 12))

    def retrieve_penalty(self, query: str, top_k: int = 8, expand_depth: int = 2, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        """Penalty retrieval combining RRF, curated penalty anchors, and structural context assembly."""
        qa_focus = ascii_lower(self._focused_behavior_text(query))
        has_known_behavior = bool(self._behavior_search_specs(qa_focus))
        scope = self.ranker._vehicle_scope(query)
        general_top_k = max(top_k * 2, 16)
        records = self.retrieve_general(query, top_k=general_top_k, expand_depth=expand_depth, plan=plan)
        known_refs = self._known_legal_ref_matches(query)
        known_chunks = self._known_chunk_matches(query)
        behavior_matches = self._behavior_text_matches(query)
        records.extend(known_refs)
        records.extend(known_chunks)
        records.extend(behavior_matches)

        scoped_docs = self.document_lookup._query_document_scope(query)
        has_168_scope = not scoped_docs or "Nghị định 168/2024/NĐ-CP" in scoped_docs
        if scope and has_168_scope and not (known_refs or known_chunks or behavior_matches):
            article_scope = self.VEHICLE_RULE_ARTICLES if has_known_behavior else self.VEHICLE_ARTICLES
            for article in article_scope.get(scope, set()):
                records.extend(self._records_by_ref_prefix(
                    "Nghị định 168/2024/NĐ-CP",
                    article,
                    reason="vehicle_article_prefix",
                    boost=0.2,
                ))

        records = self.ranker._dedupe(records)
        penalty_limit = max(top_k, 12) if has_known_behavior and not scope else top_k
        ranked = self.ranker._rerank(query, records, limit=penalty_limit, plan=plan)
        assembled = self.context_assembler.assemble(query, ranked, max_total=max(penalty_limit + 6, 16))
        for record in assembled:
            record["retrieval_reasons"] = sorted(set(record.get("retrieval_reasons", []) + ["penalty_route"]))
        return assembled

    def retrieve_sign(self, query: str, top_k: int = 8, expand_depth: int = 1, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        """Sign-specialized retrieval with deterministic visual feature mapping."""
        ai_codes = []
        enable_ai_probe = self._env_bool("RAG_ENABLE_SIGN_AI_PROBE", False)
        if enable_ai_probe and self.client and len(query.split()) > 3:
            ai_codes = self.sign_catalog.ai_semantic_probe(query, self.client)
            if ai_codes:
                logger.info("AI Probe found: %s", ai_codes)

        explicit_codes = self._sign_code_hints(query)
        explicit_set = set(explicit_codes)
        if explicit_codes:
            codes = list(dict.fromkeys(explicit_codes + ai_codes))
        else:
            codes = list(dict.fromkeys(self.sign_catalog.find_codes(query) + ai_codes))
        seed_records = self.sign_catalog.records_for_codes(codes)
        if explicit_set:
            for rec in seed_records:
                rec_codes = set((rec.get("rag_metadata") or {}).get("sign_codes") or rec.get("sign_codes") or [])
                if rec.get("rag_modality") == "sign" and (rec_codes & explicit_set or "traffic_sign_catalog" in (rec.get("retrieval_reasons") or [])):
                    rec["retrieval_score"] = max(float(rec.get("retrieval_score") or 0), 85.0)
                    rec["retrieval_reasons"] = sorted(set((rec.get("retrieval_reasons") or []) + ["exact_sign_code"]))
        seed_records.extend(self._known_chunk_matches(query))
        if self.document_lookup._looks_like_penalty_query(query):
            seed_records.extend(self._known_legal_ref_matches(query))
        seed_records.extend(self._topic_anchor_matches(query))
        seed_records.extend(self._sign_group_description_records(query, top_k))

        if not seed_records:
            seed_records.extend(self.vector_store.search(query, top_k=max(top_k * 2, 12)))

        candidates = self.ranker._dedupe(seed_records)
        return self.ranker._rerank(query, candidates, limit=top_k, plan=plan)

    def retrieve_table(self, query: str, top_k: int = 8, expand_depth: int = 1, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        """Table-specialized retrieval."""
        records = self.table_retriever.search(query, top_k=max(top_k, 10))
        records.extend(self.vector_store.search(
            query,
            top_k=max(top_k * 2, 16),
            filters={"modalities": ["table"]},
        ))
        records = self.ranker._dedupe(records)
        qa = ascii_lower(query)
        if "toc do" in qa and "cao toc" in qa:
            precise_records = [
                record for record in records
                if self._table_speed_highway_match(record, query)
            ]
            if precise_records:
                records = precise_records
            else:
                return []
        for record in records:
            record["rag_modality"] = record.get("rag_modality") or "table"
            record["retrieval_reasons"] = sorted(set(record.get("retrieval_reasons", []) + ["table_route"]))
        return self.ranker._rerank(query, records, limit=top_k, plan=plan)

    def retrieve_definition(self, query: str, top_k: int = 8, expand_depth: int = 2, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        if self._looks_like_license_points_fact(ascii_lower(query)):
            return self._retrieve_license_points_fact(top_k=top_k)
        if looks_like_statutory_fine_cap_query(query):
            return self._retrieve_statutory_fine_cap(query, top_k=top_k)
        records = self.retrieve_general(query, top_k=max(top_k * 2, 16), expand_depth=expand_depth, plan=plan)
        terms = self.ranker._definition_terms(query)
        records.extend(self.ranker._deterministic_definition_matches(terms))
        records = self.ranker._dedupe(records)
        ranked = self.ranker._rerank(query, records, limit=top_k, plan=plan)
        return self.context_assembler.assemble(query, ranked, max_total=max(top_k + 4, 12))

    def retrieve_procedure(self, query: str, top_k: int = 8, expand_depth: int = 2, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        records = self.retrieve_general(query, top_k=max(top_k * 2, 16), expand_depth=expand_depth, plan=plan)
        ranked = self.ranker._rerank(query, self.ranker._dedupe(records), limit=top_k, plan=plan)
        assembled = self.context_assembler.assemble(query, ranked, max_total=max(top_k + 4, 12))
        for record in assembled:
            record["retrieval_reasons"] = sorted(set(record.get("retrieval_reasons", []) + ["procedure_route"]))
        return assembled

    def retrieve_priority(self, query: str, top_k: int = 8, expand_depth: int = 2, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        return self.retrieve_general(query, top_k=top_k, expand_depth=expand_depth, plan=plan)

    def retrieve_scenario(self, query: str, top_k: int = 8, expand_depth: int = 2, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        records = self.retrieve_general(query, top_k=max(top_k * 2, 16), expand_depth=expand_depth, plan=plan)
        if not looks_like_table_query(query):
            text_records = [record for record in records if record.get("rag_modality") != "table"]
            if text_records:
                records = text_records
        ranked = self.ranker._rerank(query, self.ranker._dedupe(records), limit=top_k, plan=plan)
        return self.context_assembler.assemble(query, ranked, max_total=max(top_k + 4, 12))

    def retrieve_source_image(self, query: str, top_k: int = 8, expand_depth: int = 2, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        """Retrieves visual evidence from source pages, tables, figures, and sign crops."""
        raw_query_match = re.search(r"cho\s+câu\s+hỏi\s*:\s*(.+)$", query or "", flags=re.IGNORECASE | re.DOTALL)
        effective_query = raw_query_match.group(1).strip() if raw_query_match else query
        image_query = " ".join([effective_query, "ảnh trang gốc hình bảng phụ lục scan văn bản gốc căn cứ trực quan"])
        records = self.retrieve_general(image_query, top_k=max(top_k * 3, 24), expand_depth=expand_depth)
        if looks_like_table_query(effective_query):
            records.extend(self.retrieve_table(effective_query, top_k=max(top_k, 8), expand_depth=expand_depth, plan=plan))
        if looks_like_sign_query(effective_query):
            records.extend(self.retrieve_sign(effective_query, top_k=max(top_k, 8), expand_depth=expand_depth, plan=plan))
        records = self.ranker._dedupe(records)
        records = self._source_image_scope_filter(effective_query, records)
        qa = ascii_lower(effective_query)
        if "toc do" in qa and "cao toc" in qa and "toi da" in qa:
            records = [record for record in records if self._table_speed_highway_match(record, query)]
            if not records:
                return []
        for record in records:
            if record_image_paths(record):
                record["retrieval_score"] = float(record.get("retrieval_score") or 0) + 1.5
                record["retrieval_reasons"] = sorted(set(record.get("retrieval_reasons", []) + ["source_image_route"]))
        image_records = [record for record in records if record_image_paths(record)]
        return self.ranker._rerank(query, image_records or records, limit=top_k, plan=plan)

    def retrieve_document_overview(self, query: str, top_k: int = 8, expand_depth: int = 1, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        """Returns deterministic document structure: article count and article titles."""
        del expand_depth, plan
        documents = self.document_lookup._matching_documents(query)
        if not documents:
            records = self.retrieve_general(query, top_k=max(top_k * 2, 16), expand_depth=1)
            documents = self.document_lookup._documents_from_records(records)

        grouped = self.document_lookup._group_document_articles(documents)
        if not grouped:
            return self.retrieve_general(query, top_k=top_k, expand_depth=1)

        synthetic_records: List[Dict[str, Any]] = []
        supporting_records: List[Dict[str, Any]] = []
        for display_doc, article_rows in grouped:
            summary = self.document_lookup._format_document_overview(display_doc, article_rows)
            synthetic_records.append(self.document_lookup._synthetic_record(
                record_id=f"synthetic_document_overview:{self.document_lookup._safe_doc_id(display_doc)}",
                doc_name=display_doc,
                modality="document_overview",
                text=summary,
                reason="document_overview_route",
                score=100.0,
            ))
            supporting_records.extend(row["record"] for row in article_rows if row.get("record"))

        records = self.ranker._dedupe(synthetic_records + supporting_records)
        support_limit = self._env_int("RAG_OVERVIEW_SUPPORT_MAX", 64, minimum=8, maximum=160)
        return records[:max(top_k, len(synthetic_records) + support_limit)]

    def retrieve_legal_detail(self, query: str, top_k: int = 8, expand_depth: int = 1, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        """Returns all extracted chunks under a requested Article/Clause/Point."""
        del expand_depth, plan
        ref = self.document_lookup._explicit_ref_from_query(query)
        article = ref.get("article")
        if not article:
            return self.retrieve_general(query, top_k=top_k, expand_depth=1)

        documents = self.document_lookup._matching_documents(query)
        if not documents:
            documents = self.document_lookup._documents_containing_article(article)

        records: List[Dict[str, Any]] = []
        for document in documents:
            records.extend(self.document_lookup._article_detail_records(
                document,
                article,
                clause=ref.get("clause", ""),
                point=ref.get("point", ""),
            ))

        records = self.ranker._dedupe(records)
        records = sorted(records, key=self._article_sort_key)
        if not records:
            return self.retrieve_general(query, top_k=top_k, expand_depth=1)

        display_doc = self.document_lookup._display_document_for_documents(documents, records)
        summary = self.document_lookup._format_legal_detail(display_doc, article, records, clause=ref.get("clause", ""), point=ref.get("point", ""))
        images = self.document_lookup._record_images(records)
        synthetic = self.document_lookup._synthetic_record(
            record_id=f"synthetic_legal_detail:{self.document_lookup._safe_doc_id(display_doc)}:{article}:{ref.get('clause', '')}:{ref.get('point', '')}",
            doc_name=display_doc,
            modality="legal_article_detail",
            text=summary,
            reason="legal_detail_route",
            score=120.0,
            legal_reference={
                "document": display_doc,
                "article": article,
                "clause": ref.get("clause", ""),
                "point": ref.get("point", ""),
            },
            image_paths=images,
        )
        support_limit = self._env_int("RAG_LEGAL_DETAIL_SUPPORT_MAX", 40, minimum=8, maximum=120)
        return [synthetic] + records[:max(top_k - 1, support_limit)]

    def _graph_expand_records(self, seed_records: List[Dict[str, Any]], *, expand_depth: int, top_k: int) -> List[Dict[str, Any]]:
        """Expands graph neighbors and preserves them with a usable score."""
        if not seed_records:
            return []
        seed_node_ids = self.graph_store.lookup_record_nodes(seed_records)
        if not seed_node_ids:
            return []

        max_graph_nodes = self._env_int("RAG_GRAPH_MAX_EXPANDED_NODES", max(top_k * 16, 160), minimum=80, maximum=2000)
        same_ref_nodes = []
        if hasattr(self.graph_store, "same_ref_context"):
            same_ref_nodes = self.graph_store.same_ref_context(
                seed_node_ids,
                max_nodes=max(top_k * 8, 80),
                per_seed=max(top_k * 2, 24),
            )
        graph_nodes = self.graph_store.expand(
            seed_node_ids,
            depth=expand_depth,
            max_nodes=max_graph_nodes,
        )
        graph_nodes.extend(same_ref_nodes)
        chunk_meta: Dict[str, Dict[str, Any]] = {}
        for node in graph_nodes:
            if node.get("type") != "legal_chunk" or not node.get("id"):
                continue
            node_id = str(node["id"])
            distance = int(node.get("graph_distance") or 0)
            cost = float(node.get("graph_cost") if node.get("graph_cost") is not None else distance)
            current = chunk_meta.get(node_id)
            if current is None or cost < float(current.get("graph_cost") or 999):
                chunk_meta[node_id] = {
                    "graph_distance": distance,
                    "graph_cost": cost,
                    "graph_via": node.get("graph_via") or "RELATED",
                }

        if not chunk_meta:
            return []

        max_seed_score = max(float(record.get("retrieval_score") or 0) for record in seed_records)
        expanded_records = []
        for record in self.vector_store.by_source_chunk_ids(list(chunk_meta)):
            source_id = record.get("source_chunk_id") or record.get("id")
            meta = chunk_meta.get(str(source_id), {})
            distance = int(meta.get("graph_distance") or 0)
            cost = float(meta.get("graph_cost") if meta.get("graph_cost") is not None else distance)
            graph_cap = min(max(1.8, max_seed_score * 0.35), 8.0)
            graph_score = max(0.9, min(max_seed_score - (0.22 * cost), graph_cap))
            item = dict(record)
            item["retrieval_score"] = max(float(item.get("retrieval_score") or 0), graph_score)
            item["graph_distance"] = distance
            item["graph_cost"] = cost
            item["graph_via"] = meta.get("graph_via") or "RELATED"
            reason = f"graph_expand:{item['graph_via']}"
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + ["graph_expand", reason]))
            expanded_records.append(item)
        return expanded_records

    _env_int = staticmethod(_env_int)
    _env_bool = staticmethod(_env_bool)

    def _records_by_ref_prefix(
        self,
        document: str,
        article: str,
        *,
        clause: str = "",
        point: str = "",
        reason: str,
        boost: float,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        if hasattr(self.vector_store, "by_ref_prefix"):
            records = self.vector_store.by_ref_prefix(document, article, clause=clause, point=point)
        else:
            records = [
                dict(record)
                for record in self.vector_store.records
                if self._record_matches_ref(record, document, article, clause=clause, point=point)
            ]
        out = []
        for record in records[:limit] if limit else records:
            item = dict(record)
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + boost
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + [reason]))
            out.append(item)
        return out

    def _records_by_source_chunk_ids(
        self,
        source_chunk_ids: List[str],
        *,
        reason: str,
        boost: float,
        limit: Optional[int] = None,
        rag_modality: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not source_chunk_ids:
            return []
        if hasattr(self.vector_store, "by_source_chunk_ids"):
            records = self.vector_store.by_source_chunk_ids(source_chunk_ids)
        else:
            wanted = set(source_chunk_ids)
            records = [
                dict(record)
                for record in self.vector_store.records
                if str(record.get("source_chunk_id") or record.get("id") or "") in wanted
            ]

        out = []
        seen = set()
        for record in records:
            key = record.get("source_chunk_id") or record.get("id")
            if key in seen:
                continue
            seen.add(key)
            item = dict(record)
            if rag_modality:
                item["rag_modality"] = rag_modality
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + boost
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + [reason]))
            out.append(item)
            if limit and len(out) >= limit:
                break
        return out

    def _topic_anchor_matches(self, query: str) -> List[Dict[str, Any]]:
        return find_topic_anchors(self, query)

    def _records_by_text_terms(
        self,
        documents: List[str],
        term_groups: List[List[str]],
        *,
        reason: str,
        boost: float,
        limit: int = 16,
        modalities: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        document_set = set(documents)
        modality_set = set(modalities or [])
        normalized_groups = [
            [ascii_lower(term) for term in terms if term]
            for terms in term_groups
            if terms
        ]
        matches: List[Tuple[float, Dict[str, Any]]] = []
        for meta in self.ranker.indexed_records():
            if document_set and meta["doc"] not in document_set:
                continue
            if modality_set and meta["modality"] not in modality_set:
                continue
            text = meta["text"]
            if not text:
                continue
            score = 0.0
            ok = True
            for terms in normalized_groups:
                if any(term in text for term in terms):
                    score += 1.0
                else:
                    ok = False
                    break
            if not ok:
                continue
            if re.search(r"\bdieu\s+\d+", text[:120]):
                score += 0.2
            record = meta["record"]
            item = dict(record)
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + boost + score
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + [reason]))
            matches.append((score, item))
        matches.sort(key=lambda row: (row[0], float(row[1].get("retrieval_score") or 0)), reverse=True)
        return [item for _score, item in matches[:limit]]

    def _record_matches_ref(
        self,
        record: Dict[str, Any],
        document: str,
        article: str,
        *,
        clause: str = "",
        point: str = "",
    ) -> bool:
        ref = normalized_legal_reference(record)
        doc = ref.get("document") or record.get("doc_name") or ""
        if document and doc != document:
            return False
        if article and str(ref.get("article") or "") != str(article):
            return False
        if clause and str(ref.get("clause") or "") != str(clause):
            return False
        return not (point and str(ref.get("point") or "").lower() != str(point).lower())

    def _behavior_text_matches(self, query: str) -> List[Dict[str, Any]]:
        """High-precision anchors for common penalty behaviors."""
        qa = ascii_lower(self._focused_behavior_text(query))
        scope = self.ranker._vehicle_scope(query)
        specs = self._behavior_search_specs(qa)
        if not specs:
            return []
        if scope:
            target_articles = self.VEHICLE_RULE_ARTICLES.get(scope, self.VEHICLE_SCOPED_ARTICLES)
        else:
            target_articles = set().union(*self.VEHICLE_RULE_ARTICLES.values())

        indexed_nd168 = [
            meta for meta in self.ranker.indexed_records()
            if "nghi dinh 168" in meta["doc_norm"] and meta["article"] in target_articles
        ]
        out: List[Dict[str, Any]] = []
        for behavior, terms in specs:
            for meta in indexed_nd168:
                text = meta["source_norm"]
                if behavior != "accident" and "gay tai nan" in text:
                    continue
                if not any(term in text for term in terms):
                    continue
                item = dict(meta["record"])
                item["retrieval_score"] = float(item.get("retrieval_score") or 0) + 9.0
                if scope and meta["article"] in self.VEHICLE_RULE_ARTICLES.get(scope, set()):
                    item["retrieval_score"] += 1.0
                item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + [f"behavior_anchor:{behavior}"]))
                out.append(item)
                out.extend(self._parent_clause_records(item, reason=f"behavior_clause_context:{behavior}", boost=6.5))
        return out[:120]

    def _parent_clause_records(self, record: Dict[str, Any], *, reason: str, boost: float) -> List[Dict[str, Any]]:
        ref = normalized_legal_reference(record)
        document = ref.get("document") or record.get("doc_name") or ""
        article = str(ref.get("article") or "")
        clause = str(ref.get("clause") or "")
        if not (document and article and clause and ref.get("point")):
            return []
        records = self.vector_store.by_ref(document, article, clause=clause)
        out = []
        for parent in records:
            parent_ref = normalized_legal_reference(parent)
            if parent_ref.get("point"):
                continue
            if str(parent_ref.get("clause") or "") != clause:
                continue
            item = dict(parent)
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + boost
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + [reason]))
            out.append(item)
        return out

    def _behavior_search_specs(self, qa: str) -> List[Tuple[str, List[str]]]:
        specs: List[Tuple[str, List[str]]] = []
        if any(term in qa for term in ["vuot den do", "khong chap hanh tin hieu den", "den tin hieu"]):
            specs.append(("red_light", ["khong chap hanh hieu lenh cua den tin hieu"]))
        if any(term in qa for term in ["nong do con", "hoi con", "say xin", "ruou bia", "uong ruou", "ruou", "co con cao"]):
            specs.append(("alcohol", ["nong do con", "hoi tho co nong do con", "mau hoac hoi tho"]))
        if any(term in qa for term in ["vi pham toc do", "qua toc", "chay qua toc", "vuot toc", "p127", "p.127"]):
            specs.append(("speed", ["chay qua toc do", "qua toc do quy dinh", "toc do quy dinh"]))
        if any(term in qa for term in ["khong doi mu", "mu bao hiem"]):
            specs.append(("helmet", ["mu bao hiem", "khong cai quai dung quy cach"]))
        if any(term in qa for term in ["ma tuy", "chat ma tuy", "chat kich thich"]):
            specs.append(("drug", ["chat ma tuy", "chat kich thich", "trong co the co chat ma tuy"]))
        if any(term in qa for term in ["dien thoai", "thiet bi am thanh"]):
            specs.append(("phone", ["su dung dien thoai", "thiet bi am thanh", "dung tay cam va su dung dien thoai"]))
        if any(term in qa for term in ["cho theo tu 03", "cho theo 03", "cho theo 3 nguoi", "cho theo ba nguoi", "cho 3 nguoi", "cho ba nguoi"]):
            specs.append(("three_passengers", ["cho theo tu 03 nguoi tro len", "cho ba nguoi", "cho theo 03 nguoi"]))
        if any(term in qa for term in ["di vao duong cao toc", "vao duong cao toc", "vao cao toc"]):
            specs.append(("expressway_entry", ["di vao duong cao toc", "duong cao toc"]))
        if any(term in qa for term in ["khong co giay phep lai xe", "khong co gplx", "khong co bang lai", "khong bang lai", "chua co bang lai"]):
            specs.append(("no_license", ["khong co giay phep lai xe", "giay phep lai xe da bi tru het diem"]))
        if any(term in qa for term in ["nguoc chieu", "duong cam", "cam di nguoc chieu", "p102", "p.102"]):
            specs.append((
                "wrong_way",
                [
                    "di nguoc chieu cua duong mot chieu",
                    "di nguoc chieu tren duong co bien",
                    "duong co bien cam di nguoc chieu",
                    "duong mot chieu, di nguoc chieu",
                ],
            ))
        if any(term in qa for term in ["gay tai nan", "tai nan giao thong", "tai nan cho nguoi khac"]):
            specs.append(("accident", ["gay tai nan giao thong", "khong giu nguyen hien truong", "khong tro giup nguoi bi nan"]))
        return specs

    def _focused_behavior_text(self, query: str) -> str:
        match = re.search(
            r"riêng\s+(?:hành vi|vấn đề):\s*(.+?)(?:\.\s*Ngữ cảnh|\.\s*Ngữ cảnh câu hỏi gốc|$)",
            query or "",
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            return match.group(1).strip()
        return query

    def _user_authored_query_text(self, query: str) -> str:
        """Extracts user-authored text without planner-injected article or vehicle hints."""
        text = (query or "").strip()
        origin_match = re.search(
            r"(?:Ngữ cảnh(?: câu hỏi gốc)?|Câu hỏi gốc)\s*:\s*(.+)$",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if origin_match:
            text = origin_match.group(1).strip()
        return re.sub(r"\s*\([^()]*\bĐiều\s+\d+[^()]*\)\s*$", "", text, flags=re.IGNORECASE).strip()

    def _focused_query_with_context(self, query: str) -> str:
        """Isolates wrapped slot behavior while preserving outer vehicle, age, and statute context."""
        focus = self._focused_behavior_text(query)
        if focus == query:
            if re.search(r"\([^()]*\bĐiều\s+\d+[^()]*\)\s*$", query or ""):
                return self._user_authored_query_text(query)
            return query
        parts = [focus]
        if not self.ranker._vehicle_scope(focus):
            outer_scope = self.ranker._vehicle_scope(query)
            if outer_scope:
                parts.append(vehicle_label(outer_scope))
        if not re.search(r"\b1[0-7]\s*tuoi\b", ascii_lower(focus)):
            for age_match in re.findall(r"\b1[0-7]\s*tuổi\b", query or "", flags=re.IGNORECASE):
                parts.append(age_match)
        focus_docs = set(self.document_lookup._matching_documents(focus))
        for doc in self.document_lookup._matching_documents(query):
            if doc not in focus_docs:
                parts.append(doc)
        return " ".join(part for part in parts if part).strip()

    def _source_image_scope_filter(self, query: str, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        qa = ascii_lower(query)
        is_procedure_query = any(term in qa for term in ["thu tuc", "ho so", "cap doi", "cap lai", "sat hach", "dao tao"])
        is_penalty_or_scenario = bool(self._behavior_search_specs(qa)) or any(term in qa for term in ["phat", "xu phat", "tai nan", "vi pham"])
        if not is_penalty_or_scenario or is_procedure_query:
            return records

        scoped: List[Dict[str, Any]] = []
        for record in records:
            ref = normalized_legal_reference(record)
            doc = ascii_lower(ref.get("document") or record.get("doc_name") or "")
            if any(term in doc for term in ["nghi dinh 168", "luat trat tu", "qcvn", "thong tu 51"]):
                scoped.append(record)
        return scoped or records

    def _expand_query(self, query: str) -> str:
        """Enriches query with legal synonyms to improve recall."""
        q = query.lower()
        qa = ascii_lower(query)
        exp = []
        if "xe máy" in q:
            exp.append("xe mô tô xe gắn máy người điều khiển xe")
        if "phân khối lớn" in q or "phan khoi lon" in qa:
            exp.append("trên 125 cm3 công suất trên 11 kW giấy phép lái xe hạng A")
        if any(term in qa for term in ["chua du tuoi", "khong du tuoi", "bao nhieu tuoi", "may tuoi", "do tuoi", "du tuoi"]) or bool(re.search(r"\b1[4-7]\s*tuoi\b", qa)):
            exp.append("độ tuổi của người lái xe điều kiện điều khiển phương tiện người đủ 16 tuổi 18 tuổi từ đủ 14 tuổi đến dưới 16 tuổi")
        if any(term in qa for term in ["dung ten xe", "chu xe", "chu phuong tien", "giao xe", "lay xe"]) and any(term in qa for term in ["tuoi", "chua du", "khong co bang", "phat lay", "cua bo", "cua me"]):
            exp.append("chủ phương tiện giao xe hoặc để cho người không đủ điều kiện điều khiển xe tham gia giao thông")
        if "vượt đèn đỏ" in q or "vuot den do" in qa:
            exp.append("không chấp hành tín hiệu đèn giao thông")
        if "hơi cồn" in q or "nồng độ cồn" in q or "say xỉn" in q or "hoi con" in qa or "nong do con" in qa or "say xin" in qa:
            exp.append("điều khiển xe trên đường mà trong máu hoặc hơi thở có nồng độ cồn")
        if "tốc độ" in q or "qua toc" in qa or "p127" in qa or "p.127" in qa:
            exp.append("điều khiển xe chạy quá tốc độ quy định tốc độ tối đa cho phép")
        if "không đội mũ" in q or "khong doi mu" in qa:
            exp.append("không đội mũ bảo hiểm cho người đi mô tô xe máy")
        if "ngược chiều" in q or "nguoc chieu" in qa:
            exp.append("đi ngược chiều đường một chiều đi vào đường cấm")
        if "cao tốc" in q and any(term in qa for term in ["xe may", "mo to", "gan may"]):
            exp.append("điều khiển xe mô tô xe gắn máy đi vào đường cao tốc")
        if any(term in qa for term in ["tai nan", "va cham", "bo tron khoi hien truong", "roi khoi hien truong"]):
            exp.append("gây tai nạn giao thông trách nhiệm người điều khiển phương tiện giữ nguyên hiện trường đưa người bị nạn đi cấp cứu")
        if any(term in qa for term in ["lai xe lien tuc", "lai lien tuc", "khong nghi", "chay mot mach"]) and any(term in qa for term in ["tieng", "gio"]):
            exp.append("thời gian làm việc của người lái xe ô tô kinh doanh vận tải lái xe liên tục không quá 04 giờ")
        if "p.102" in q or "p102" in qa:
            exp.append("cấm đi ngược chiều đi vào đường cấm")
        if any(term in qa for term in ["canh sat giao thong", "csgt", "nguoi dieu khien giao thong", "chi huy giao thong"]):
            exp.append("người điều khiển giao thông hiệu lệnh thứ tự ưu tiên chấp hành báo hiệu đường bộ")
        if self._looks_like_license_points_fact(qa):
            exp.append("Điều 58 điểm của giấy phép lái xe bao gồm 12 điểm")
        return " ".join([query, *exp]).strip()

    _looks_like_license_points_fact = staticmethod(looks_like_license_points_fact)

    def _retrieve_license_points_fact(self, *, top_k: int) -> List[Dict[str, Any]]:
        records = self._records_by_ref_prefix(
            "Luật Trật tự ATGT 2024 (Tiếp)",
            "58",
            clause="1",
            reason="topic_license_points_total",
            boost=72.0,
            limit=40,
        )
        records.sort(
            key=lambda record: (
                "bao gom 12 diem" not in ascii_lower(source_text(record)),
                -float(record.get("retrieval_score") or 0),
            )
        )
        return records[:max(top_k, 8)]

    def _retrieve_statutory_fine_cap(self, query: str, *, top_k: int) -> List[Dict[str, Any]]:
        documents = self.document_lookup._matching_documents(query) or ["Nghị định 336/2025/NĐ-CP"]
        records: List[Dict[str, Any]] = []
        for document in documents:
            records.extend(self._records_by_ref_prefix(
                document,
                "3",
                clause="1",
                reason="topic_statutory_fine_cap",
                boost=96.0,
                limit=24,
            ))
        records = self.ranker._dedupe(records)
        records.sort(
            key=lambda record: (
                "muc phat tien toi da" not in ascii_lower(source_text(record)),
                -float(record.get("retrieval_score") or 0),
            )
        )
        return records[:max(top_k, 8)]

    def _sign_group_description_records(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Finds high-level definitions for sign categories."""
        q = query.lower()
        qa = ascii_lower(query)
        if "biển báo cấm" in q or "biển cấm" in q:
            return self.vector_store.search("nhóm biển báo cấm biển tròn viền đỏ nền trắng", top_k=2)
        if "biển hiệu lệnh" in q:
            return self.vector_store.search("nhóm biển hiệu lệnh biển tròn nền xanh", top_k=2)
        if "biển cảnh báo" in q or "biển nguy hiểm" in q or "tam giac" in qa or "canh bao" in qa:
            return self.vector_store.search("nhóm biển báo nguy hiểm cảnh báo hình tam giác viền đỏ nền vàng", top_k=2)
        return []

    def _table_speed_highway_match(self, record: Dict[str, Any], query: str) -> bool:
        table = record.get("table") if isinstance(record.get("table"), dict) else {}
        parts = [
            source_text(record),
            record.get("rag_text") or "",
            table.get("caption") or "",
            table.get("text") or "",
        ]
        for key in ["headers", "columns", "rows"]:
            value = table.get(key)
            if isinstance(value, list):
                parts.append(" ".join(str(item or "") for item in value))
        text = ascii_lower(" ".join(parts))
        if "cao toc" not in text:
            return False
        has_speed_word = bool(re.search(r"\btoc\s+do\b", text))
        has_speed_unit = "km/h" in text or "km / h" in text
        if "toi da" in ascii_lower(query):
            return "toc do toi da" in text or "toc do toi da cho phep" in text
        return has_speed_unit or has_speed_word

    def _sign_code_hints(self, query: str) -> List[str]:
        """Extracts codes like P.102 directly from text."""
        codes = [normalize_sign_code(m.group(0)) for m in SIGN_CODE_RE.finditer(query)]
        return [code for code in codes if self.sign_catalog.lookup(code)]

    def _exact_sign_matches(self, query: str) -> List[Dict[str, Any]]:
        """Quick lookup for sign-specific records in the vector DB."""
        codes = self._sign_code_hints(query)
        if not codes:
            return []
        out = []
        for record in self.vector_store.records:
            if not any(c in record.get("sign_codes", []) for c in codes):
                continue
            item = dict(record)
            item["retrieval_score"] = float(item.get("retrieval_score") or 0) + 38.0
            item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + ["exact_sign_code"]))
            out.append(item)
        return out

    def _exact_ref_matches(self, query: str) -> List[Dict[str, Any]]:
        """Fetches records matching user-authored Điều/Khoản references."""
        clean_query = self._user_authored_query_text(query)
        refs = extract_explicit_legal_refs(clean_query)
        if not refs:
            return []
        scoped_docs = set(self.document_lookup._matching_documents(clean_query))
        results = []
        for ref in refs:
            hits = []
            for record in self.vector_store.records:
                record_ref = normalized_legal_reference(record)
                doc_name = str(record.get("doc_name") or record_ref.get("document") or "")
                if scoped_docs and doc_name not in scoped_docs:
                    continue
                meta = record.get("rag_metadata") or {}
                article = str(record.get("article") or record_ref.get("article") or meta.get("article") or "")
                clause = str(record.get("clause") or record_ref.get("clause") or meta.get("clause") or "")
                point = str(record.get("point") or record_ref.get("point") or meta.get("point") or "")
                if article != ref["article"]:
                    continue
                if ref.get("clause") and clause != ref["clause"]:
                    continue
                if ref.get("point") and point.lower() != ref["point"].lower():
                    continue
                item = dict(record)
                item["retrieval_score"] = float(item.get("retrieval_score") or 0) + 2.0
                item["retrieval_reasons"] = sorted(set(item.get("retrieval_reasons", []) + ["exact_legal_ref"]))
                hits.append(item)
            results.extend(hits)
        return results

    def _known_legal_ref_matches(self, query: str) -> List[Dict[str, Any]]:
        """Adds deterministic anchors for common multi-step traffic scenarios."""
        qa = ascii_lower(self._focused_query_with_context(query))
        specs = known_reference_specs(qa)

        out: List[Dict[str, Any]] = []
        seen = set()
        for document, article, reason, clause, point, boost in specs:
            for record in self._records_by_ref_prefix(document, article, clause=clause, point=point, reason=reason, boost=boost):
                key = (record.get("source_chunk_id") or record.get("id"), reason)
                if key in seen:
                    continue
                seen.add(key)
                out.append(record)
        return out

    def _known_chunk_matches(self, query: str) -> List[Dict[str, Any]]:
        """Adds narrow source-chunk anchors when extracted references are noisy."""
        qa = ascii_lower(self._focused_query_with_context(query))
        out: List[Dict[str, Any]] = []
        seen = set()
        for needles, source_chunk_ids, reason, boost, modality in SOURCE_CHUNK_ANCHORS:
            if not all(needle in qa for needle in needles):
                continue
            for record in self._records_by_source_chunk_ids(
                list(source_chunk_ids),
                reason=reason,
                boost=boost,
                rag_modality=modality,
            ):
                key = (record.get("source_chunk_id") or record.get("id"), reason)
                if key in seen:
                    continue
                seen.add(key)
                out.append(record)
        return out

    @property
    def document_lookup(self) -> LegalDocumentLookup:
        lookup = self.__dict__.get("_document_lookup")
        if lookup is None:
            lookup = LegalDocumentLookup(
                self.__dict__.get("vector_store"),
                records_by_ref_prefix=self._records_by_ref_prefix,
                sign_code_hints=self._sign_code_hints,
            )
            self._document_lookup = lookup
        return lookup

    @property
    def aggregator(self) -> LegalAggregator:
        agg = self.__dict__.get("_aggregator")
        if agg is None:
            agg = LegalAggregator(self.__dict__.get("vector_store"), self.document_lookup)
            self._aggregator = agg
        return agg

    @property
    def ranker(self) -> LegalRanker:
        rk = self.__dict__.get("_ranker")
        if rk is None:
            rk = LegalRanker(
                self.__dict__.get("vector_store"),
                self.document_lookup,
                behavior_search_specs=self._behavior_search_specs,
                focused_behavior_text=self._focused_behavior_text,
                reranker_model=self.__dict__.get("_reranker_model_init", ""),
                use_reranker=self.__dict__.get("_use_reranker_init", True),
            )
            self._ranker = rk
        return rk

    @property
    def context_assembler(self) -> LegalContextAssembler:
        assembler = self.__dict__.get("_context_assembler")
        if assembler is None:
            assembler = LegalContextAssembler(self.__dict__.get("vector_store"))
            self._context_assembler = assembler
        return assembler

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in {"_document_lookup", "_aggregator", "_ranker", "_context_assembler", "_reranker_model_init", "_use_reranker_init"}:
            raise AttributeError(name)
        for component in (self.document_lookup, self.aggregator, self.ranker):
            if hasattr(component, name):
                return getattr(component, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    @property
    def reranker(self) -> Any:
        return self.ranker.reranker

    @reranker.setter
    def reranker(self, value: Any) -> None:
        self.ranker.reranker = value

    def retrieve_aggregation(self, query: str, top_k: int = 8, expand_depth: int = 1, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        return self.aggregator.retrieve_aggregation(query, top_k=top_k, expand_depth=expand_depth, plan=plan)

    def _matching_documents(self, query: str) -> List[str]:
        return self.document_lookup._matching_documents(query)

    def _synthetic_record(self, **kwargs: Any) -> Dict[str, Any]:
        return self.document_lookup._synthetic_record(**kwargs)

    def _dedupe(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return self.ranker._dedupe(records)

    def _looks_like_license_vehicle_mismatch_query(self, query: str) -> bool:
        return self.aggregator._looks_like_license_vehicle_mismatch_query(query)

    def _looks_like_aggregation_query(self, query: str) -> bool:
        return self.aggregator._looks_like_aggregation_query(query)

    def _should_model_rerank(self, query: str, ranked: List[Dict[str, Any]], plan: Optional[QueryPlan]) -> bool:
        return self.ranker._should_model_rerank(query, ranked, plan)

    def _rerank(self, query: str, candidates: List[Dict[str, Any]], limit: int, plan: Optional[QueryPlan] = None) -> List[Dict[str, Any]]:
        return self.ranker._rerank(query, candidates, limit=limit, plan=plan)

    def _ensure_reranker(self) -> bool:
        return self.ranker._ensure_reranker()
