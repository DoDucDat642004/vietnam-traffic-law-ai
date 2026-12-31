import logging
import re
from typing import Any, Dict, List, Optional

from src.rag.hybrid_vector_store import HybridLegalVectorStore
from src.rag.legal_graph_store import DeterministicLegalGraphStore
from src.rag.legal_utils import (
    ascii_lower,
    looks_like_sign_query,
    looks_like_statutory_fine_cap_query,
    looks_like_table_query,
    record_image_paths,
)
from src.rag.query_planner import LegalQueryPlanner, QueryIntent, QueryPlan
from src.rag.rag_environment import _env_bool, _env_int
from src.rag.structured_table_retriever import StructuredTableRetriever
from src.rag.traffic_sign_catalog import TrafficSignCatalog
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

from src.rag.retriever_record_matchers import RetrieverRecordMatcherMixin

class CustomLegalRetriever(RetrieverRecordMatcherMixin):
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
        qa = ascii_lower(query)
        raw_lower = (query or "").lower()
        explicit_table_request = (
            "bảng" in raw_lower
            or any(term in qa for term in ("phu luc", "bieu mau", "tra bang", "dong cot", "dong du lieu", "cot du lieu"))
        )
        if not explicit_table_request and not ("toc do" in qa and "cao toc" in qa):
            records.extend(self.vector_store.search(query, top_k=max(top_k, 10)))
        records = self.ranker._dedupe(records)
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
            record["rag_modality"] = record.get("rag_modality") or "text"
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
