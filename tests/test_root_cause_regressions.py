"""TDD regression tests targeting architectural root causes in retrieval, ranking, decomposition, and rendering."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rank_bm25 import BM25Okapi

# Stub optional google.genai SDK for offline test execution if absent
if "google.genai" not in sys.modules:
    google_mod = sys.modules.get("google") or types.ModuleType("google")
    genai_mod = types.ModuleType("google.genai")
    types_mod = types.ModuleType("google.genai.types")

    class _DummyConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    types_mod.GenerateContentConfig = _DummyConfig
    types_mod.Part = _DummyConfig
    genai_mod.types = types_mod
    genai_mod.Client = _DummyConfig
    google_mod.genai = genai_mod
    sys.modules.setdefault("google", google_mod)
    sys.modules["google.genai"] = genai_mod
    sys.modules["google.genai.types"] = types_mod

from src.rag.adaptive_query import AdaptiveQuestionAnalyzer
from src.rag.custom_legal_retriever import CustomLegalRetriever
from src.rag.hybrid_vector_store import HybridLegalVectorStore
from src.rag.legal_answer_renderer import LegalAnswerRenderer
from src.rag.legal_document_lookup import LegalDocumentLookup
from src.rag.legal_graph_rag import LegalGraphRAG
from src.rag.legal_ranking import LegalRanker
from src.rag.legal_utils import ascii_lower, tokenize
from src.rag.query_classifiers import looks_like_out_of_scope
from src.rag.query_planner import LegalQueryPlanner
from src.rag.sequential_retrieval import (
    SequentialEvidenceSlot,
    SequentialRetrievalOrchestrator,
    SequentialRetrievalResult,
)


class _DummyGraphStore:
    def lookup_record_nodes(self, _records):
        return []

    def expand(self, _seed_ids, *, depth=1, max_nodes=100):
        return []


class RootCauseRegressionsTest(unittest.TestCase):
    def test_bm25_search_collapses_expanded_chunk_clones_and_uses_full_weight_when_bm25_only(self):
        """RC1: High-expansion chunks (up to 190 views) must not starve distinct articles out of top_k."""
        store = HybridLegalVectorStore.__new__(HybridLegalVectorStore)
        store.embedder = None
        store.index = None
        store.records = []

        # 65 expanded figure/sign/text clones of one noisy QCVN chunk that shares query words
        for idx in range(65):
            store.records.append({
                "id": f"qcvn_clone_{idx}",
                "source_chunk_id": "qcvn_noisy_parent",
                "doc_name": "QCVN 41:2024 (Thông tư 51/2024)",
                "rag_modality": "sign" if idx > 0 else "text",
                "rag_text": "Học sinh lớp 10 đi xe gắn máy 50cc qua cột kilômét đường bộ",
                "source_body_exact": "Học sinh lớp 10 đi xe gắn máy 50cc qua cột kilômét đường bộ",
            })

        # Two distinct statutory articles with slightly lower raw BM25 scores
        store.records.append({
            "id": "ltt_59_1_a",
            "source_chunk_id": "ltt_59_1_a",
            "doc_name": "Luật Trật tự ATGT 2024 (Tiếp)",
            "rag_modality": "text",
            "rag_text": "Người đủ 16 tuổi trở lên được điều khiển xe gắn máy dung tích dưới 50cc",
            "source_body_exact": "Người đủ 16 tuổi trở lên được điều khiển xe gắn máy dung tích dưới 50cc",
        })
        store.records.append({
            "id": "nd168_32_10",
            "source_chunk_id": "nd168_32_10",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "rag_modality": "text",
            "rag_text": "Phạt chủ phương tiện giao xe gắn máy cho người không đủ điều kiện độ tuổi đi học",
            "source_body_exact": "Phạt chủ phương tiện giao xe gắn máy cho người không đủ điều kiện độ tuổi đi học",
        })

        store.documents = [r["rag_text"] for r in store.records]
        store.bm25 = BM25Okapi([tokenize(doc) for doc in store.documents])
        store._build_lookup_maps()

        hits = store.search("Học sinh lớp 10 mới 15 tuổi đi xe gắn máy 50cc đi học chủ xe bị phạt", top_k=5)
        hit_source_ids = {r["source_chunk_id"] for r in hits}

        self.assertIn("ltt_59_1_a", hit_source_ids)
        self.assertIn("nd168_32_10", hit_source_ids)
        self.assertGreaterEqual(float(hits[0]["base_retrieval_score"]), 0.95)

    def test_rerank_never_evicts_direct_bm25_seeds_behind_graph_expand_pool_cap(self):
        """RC2: Graph-expanded neighbors (>=0.90) must not push direct BM25 hits (<=0.35) into tail (rrf=0)."""
        candidates = []
        for idx in range(135):
            candidates.append({
                "source_chunk_id": f"graph_neighbor_{idx}",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "27", "clause": str(idx)},
                "source_body_exact": "Quy định xử phạt vận tải không liên quan",
                "retrieval_score": 1.2,
                "retrieval_reasons": ["graph_expand", "graph_expand:SAME_CHAPTER"],
            })

        target_bm25 = {
            "source_chunk_id": "ltt_64_1",
            "doc_name": "Luật Trật tự ATGT 2024 (Tiếp)",
            "legal_reference": {"document": "Luật Trật tự ATGT 2024 (Tiếp)", "article": "64", "clause": "1"},
            "source_body_exact": "Thời gian lái xe liên tục của người lái xe ô tô không quá 04 giờ.",
            "base_retrieval_score": 0.24,
            "retrieval_score": 0.24,
            "retrieval_reasons": ["bm25"],
        }
        candidates.append(target_bm25)

        store = SimpleNamespace(records=candidates)
        lookup = LegalDocumentLookup(store)
        ranker = LegalRanker(
            store,
            lookup,
            behavior_search_specs=lambda _q: [],
            focused_behavior_text=lambda q: q,
            use_reranker=False,
        )
        ranked = ranker._rerank("Thời gian lái xe ô tô liên tục không quá mấy giờ?", candidates, limit=5)
        self.assertEqual(ranked[0]["source_chunk_id"], "ltt_64_1")
        self.assertGreater(float(ranked[0]["retrieval_rank_score"]), 0.0)

    def test_traffic_sign_catalog_contract_and_retrieve_sign_preserve_qcvn_sign_modality(self):
        """RC3: traffic_sign_catalog must rank in rank_anchor and prefer dedicated sign definitions over TOC lists."""
        toc_record = {
            "id": "qcvn_ch3_toc",
            "source_chunk_id": "qcvn_ch3_toc",
            "doc_name": "QCVN 41:2024 (Thông tư 51/2024)",
            "legal_reference": {"document": "QCVN 41:2024 (Thông tư 51/2024)", "chapter": "Chương 3", "clause": "22"},
            "rag_modality": "sign",
            "source_body_exact": "- Biển số P.101: Đường cấm; - Biển số P.102: Cấm đi ngược chiều; - Biển số P.123a: Cấm rẽ trái; " * 25,
            "rag_text": "- Biển số P.101: Đường cấm; - Biển số P.102: Cấm đi ngược chiều; - Biển số P.123a: Cấm rẽ trái; " * 25,
            "figures": [{"code": "P.123a", "name": "Cấm rẽ trái", "image_path": "img/p123a.png"}],
        }
        appendix_def_record = {
            "id": "qcvn_app_b23",
            "source_chunk_id": "qcvn_app_b23",
            "doc_name": "QCVN 41:2024 (Thông tư 51/2024)",
            "legal_reference": {"document": "QCVN 41:2024 (Thông tư 51/2024)", "section": "Mục B.23 Phụ lục B"},
            "rag_modality": "text",
            "source_body_exact": '# B.23 Biển số P.123a "Cấm rẽ trái" và Biển số P.123b "Cấm rẽ phải". Biển không có giá trị cấm quay đầu xe.',
            "rag_text": '# B.23 Biển số P.123a "Cấm rẽ trái" và Biển số P.123b "Cấm rẽ phải". Biển không có giá trị cấm quay đầu xe.',
            "figures": [{"code": "P.123a", "name": "Cấm rẽ trái", "image_path": "img/p123a.png"}],
        }
        r411_record = {
            "id": "qcvn_app_d13",
            "source_chunk_id": "qcvn_app_d13",
            "doc_name": "QCVN 41:2024 (Thông tư 51/2024)",
            "legal_reference": {"document": "QCVN 41:2024 (Thông tư 51/2024)", "section": "Mục D.13 Phụ lục D"},
            "rag_modality": "sign",
            "source_body_exact": '# D.13 Biển số R.411 "Hướng đi trên mỗi làn đường phải theo" phối hợp với vạch mũi tên.',
            "rag_text": '# D.13 Biển số R.411 "Hướng đi trên mỗi làn đường phải theo" phối hợp với vạch mũi tên.',
            "figures": [{"code": "R.411", "name": "Hướng đi trên mỗi làn đường phải theo", "image_path": "img/r411.png"}],
        }
        lane_law_records = [
            {
                "id": f"ltt_13_{i}",
                "source_chunk_id": f"ltt_13_{i}",
                "doc_name": "Luật Trật tự ATGT 2024",
                "legal_reference": {"document": "Luật Trật tự ATGT 2024", "article": "13", "clause": str(i)},
                "rag_modality": "text",
                "source_body_exact": f"Khoản {i} Điều 13 sử dụng làn đường phải đi đúng làn đường quy định.",
                "rag_text": f"Khoản {i} Điều 13 sử dụng làn đường phải đi đúng làn đường quy định.",
            }
            for i in range(1, 14)
        ]
        all_records = [toc_record, appendix_def_record, r411_record, *lane_law_records]

        store = HybridLegalVectorStore.__new__(HybridLegalVectorStore)
        store.embedder = None
        store.index = None
        store.records = all_records
        store.documents = [r["rag_text"] for r in all_records]
        store.bm25 = BM25Okapi([tokenize(d) for d in store.documents])
        store._build_lookup_maps()

        retriever = CustomLegalRetriever(store, _DummyGraphStore(), use_reranker=False)
        self.assertTrue(LegalRanker._is_curated_anchor_reason("exact_sign_code"))
        self.assertFalse(LegalRanker._is_curated_anchor_reason("traffic_sign_catalog"))

        p123_entry = retriever.sign_catalog.lookup("P.123a")
        self.assertIsNotNone(p123_entry)
        self.assertEqual(p123_entry.source_record["source_chunk_id"], "qcvn_app_b23")

        sign_hits = retriever.retrieve_sign(
            "Biển R.411 hướng đi trên mỗi làn đường phải theo được dùng thế nào khi có vạch mũi tên khác hướng?",
            top_k=5,
        )
        self.assertTrue(any(r.get("rag_modality") == "sign" and "QCVN" in (r.get("doc_name") or "") for r in sign_hits))
        self.assertEqual(sign_hits[0].get("rag_modality"), "sign")

        non_code_priority_hits = retriever.retrieve_sign(
            "Khi đồng thời có người điều khiển giao thông, tín hiệu đèn giao thông và biển báo hiệu thì tuân theo hiệu lệnh nào?",
            top_k=5,
        )
        self.assertEqual(non_code_priority_hits[0].get("id"), "synthetic_qcvn_4_1_signal_priority_order")

    def test_planner_and_analyzer_preserve_multi_offense_and_compound_slots(self):
        """RC4: Subquestion dedupe must compare focused behavior text, not shared 'Ngữ cảnh: <full query>' tails."""
        planner = LegalQueryPlanner()
        analyzer = AdaptiveQuestionAnalyzer()

        q_multi = (
            "Tối qua tôi đi xe máy không đội mũ bảo hiểm, vừa chạy vừa bấm điện thoại xem bản đồ "
            "rồi vượt luôn đèn đỏ ở ngã tư nhưng may chưa va quẹt ai. Tổng cộng tôi bị phạt bao nhiêu tiền và trừ mấy điểm?"
        )
        plan_multi = planner.rule_plan(q_multi)
        prof_multi = analyzer.analyze(q_multi, plan_multi)
        penalty_slots_multi = [s for s in prof_multi.evidence_slots if s["facet"] == "penalty"]
        self.assertGreaterEqual(len(penalty_slots_multi), 3)

        q_compound = (
            "Con tôi học lớp 10 mới 15 tuổi lấy xe gắn máy 50cc của bố đi học thì cháu bị phạt thế nào "
            "và bố đứng tên xe có bị phạt lây không?"
        )
        plan_comp = planner.rule_plan(q_compound)
        prof_comp = analyzer.analyze(q_compound, plan_comp)
        penalty_slots_comp = [s for s in prof_comp.evidence_slots if s["facet"] == "penalty"]
        self.assertGreaterEqual(len(penalty_slots_comp), 2)

    def test_records_by_text_terms_uses_indexed_lexical_cache_and_orchestrator_dedupes_identical_calls(self):
        """RC5: _records_by_text_terms must not re-run ascii_lower O(N) per call; orchestrator must memoize identical slot retrievals."""
        recs = [
            {
                "id": f"rec_{i}",
                "source_chunk_id": f"rec_{i}",
                "doc_name": "Luật Trật tự ATGT 2024",
                "legal_reference": {"document": "Luật Trật tự ATGT 2024", "article": "11", "clause": str(i)},
                "rag_modality": "text",
                "source_body_exact": "Thứ tự ưu tiên chấp hành báo hiệu đường bộ biển báo tạm thời và cố định" if i == 1 else f"Đoạn văn bản {i}",
                "rag_text": "Thứ tự ưu tiên chấp hành báo hiệu đường bộ biển báo tạm thời và cố định" if i == 1 else f"Đoạn văn bản {i}",
            }
            for i in range(40)
        ]
        store = HybridLegalVectorStore.__new__(HybridLegalVectorStore)
        store.embedder = None
        store.index = None
        store.records = recs
        store.documents = [r["rag_text"] for r in recs]
        store.bm25 = BM25Okapi([tokenize(d) for d in store.documents])
        store._build_lookup_maps()

        retriever = CustomLegalRetriever(store, _DummyGraphStore(), use_reranker=False)
        retriever.ranker._ensure_lexical_index()

        with patch("src.rag.custom_legal_retriever.ascii_lower", wraps=ascii_lower) as spy_ascii:
            matched = retriever._records_by_text_terms(
                ["Luật Trật tự ATGT 2024"],
                [["thu tu uu tien", "chap hanh bao hieu duong bo"], ["tam thoi"]],
                reason="test_cached_terms",
                boost=10.0,
            )
            self.assertEqual(len(matched), 1)
            self.assertLess(spy_ascii.call_count, 10)

        general_calls = []

        class _CountingRetriever:
            def retrieve_general(self, q, top_k=6, expand_depth=1, plan=None):
                general_calls.append(q)
                return [dict(recs[1], retrieval_rank_score=50.0)]

            def retrieve_priority(self, q, top_k=6, expand_depth=1, plan=None):
                return self.retrieve_general(q, top_k=top_k, expand_depth=expand_depth, plan=plan)

            def retrieve_scenario(self, q, top_k=6, expand_depth=1, plan=None):
                return self.retrieve_general(q, top_k=top_k, expand_depth=expand_depth, plan=plan)

        orch = SequentialRetrievalOrchestrator(retriever=_CountingRetriever(), generator_fn=lambda _q, _c, **_kw: "400.000 đồng")
        plan = SimpleNamespace(intent=SimpleNamespace(value="priority"))
        profile = SimpleNamespace(
            facets=["scenario", "priority", "rule"],
            retrieval_budget={"evidence_slot_top_k": 5, "max_contexts": 10, "expand_depth": 1},
            evidence_slots=[
                {"facet": "scenario", "query": "Xe ưu tiên gặp đèn đỏ", "priority": 1},
                {"facet": "priority", "query": "Xe ưu tiên gặp đèn đỏ", "priority": 2},
                {"facet": "rule", "query": "Xe ưu tiên gặp đèn đỏ", "priority": 3},
            ],
        )
        orch.orchestrate("Xe ưu tiên gặp đèn đỏ", profile, plan)
        self.assertEqual(len(general_calls), 1)

    def test_out_of_scope_and_facet_classifiers_eliminate_precedence_and_substring_bugs(self):
        """RC6: Out-of-scope must respect positive domain signals; 'công an trình báo' != priority; 'Top 10 ... là gì' != definition."""
        in_scope_queries = [
            "Nâng hạng từ B lên C1 cần thời gian lái an toàn và số km tối thiểu bao nhiêu?",
            "Trong đào tạo nâng hạng, trường hợp học viên đã có chứng chỉ sơ cấp nghề thì miễn môn nào?",
            "Một người học lái hạng B số tự động là người khuyết tật bàn chân phải cần điều kiện gì?",
            "Hàng ký gửi bị mất thì đơn vị vận tải luôn phải bồi thường hay có trường hợp miễn bồi thường?",
            "Trường hợp khẩn cấp chưa kịp bố trí hệ thống biển cấm đường thì tín hiệu nào có giá trị ngăn cấm đường?",
        ]
        for q in in_scope_queries:
            self.assertFalse(looks_like_out_of_scope(ascii_lower(q)), msg=f"Falsely rejected in-scope query: {q}")

        out_of_scope_queries = [
            "Mua xe ô tô trả góp ngân hàng lãi suất bao nhiêu phần trăm một năm và phí bảo hiểm thân vỏ hãng nào rẻ nhất?",
            "Cách nấu phở bò ngon tại nhà chuẩn vị Hà Nội?",
            "Giá vàng hôm nay tăng hay giảm bao nhiêu?",
        ]
        for q in out_of_scope_queries:
            self.assertTrue(looks_like_out_of_scope(ascii_lower(q)), msg=f"Failed to reject out-of-scope query: {q}")

        planner = LegalQueryPlanner()
        analyzer = AdaptiveQuestionAnalyzer()

        q_police_report = (
            "Tôi lái xe va chạm làm người đi xe máy bị thương nặng nên chở nạn nhân vào bệnh viện cấp cứu "
            "rồi mới ra công an trình báo. Như vậy có bị ghép lỗi bỏ trốn khỏi hiện trường không?"
        )
        plan_report = planner.rule_plan(q_police_report)
        prof_report = analyzer.analyze(q_police_report, plan_report)
        self.assertNotIn("priority", prof_report.facets)

        q_agg = "Top 10 hành vi hay vi phạm nhất là gì?"
        plan_agg = planner.rule_plan(q_agg)
        prof_agg = analyzer.analyze(q_agg, plan_agg)
        self.assertEqual(prof_agg.facets, ["aggregation"])

        rag = LegalGraphRAG.__new__(LegalGraphRAG)
        self.assertFalse(rag._should_use_sequential(prof_agg))

    def test_extractive_answer_includes_top_evidence_across_distinct_sequential_slots(self):
        """RC7: Multi-slot extractive fallback must represent each must_answer hit slot instead of 4 rows from slot 0."""
        renderer = LegalAnswerRenderer()
        s0_recs = [
            {
                "source_chunk_id": f"nd168_7_2_{pt}",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "2", "point": pt},
                "source_body_exact": f"{pt}) Không đội mũ bảo hiểm cho người đi mô tô, xe máy nhánh {idx};",
                "penalties": {"main_penalty": {"raw_text": "Phạt tiền từ 400.000 đồng đến 600.000 đồng", "min_amount_vnd": 400000, "max_amount_vnd": 600000}},
                "retrieval_slot_id": "slot_0",
                "retrieval_slot_facet": "penalty",
                "retrieval_rank_score": 90.0 - idx,
            }
            for idx, pt in enumerate(["h", "i", "k", "l"])
        ]
        s1_rec = {
            "source_chunk_id": "nd168_7_4_d",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "4", "point": "đ"},
            "source_body_exact": "đ) Người đang điều khiển xe sử dụng điện thoại;",
            "penalties": {"main_penalty": {"raw_text": "Phạt tiền từ 800.000 đồng đến 1.000.000 đồng", "min_amount_vnd": 800000, "max_amount_vnd": 1000000}},
            "retrieval_slot_id": "slot_1",
            "retrieval_slot_facet": "penalty",
            "retrieval_rank_score": 70.0,
        }
        s2_rec = {
            "source_chunk_id": "nd168_7_7_c",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "7", "point": "c"},
            "source_body_exact": "c) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông;",
            "penalties": {"main_penalty": {"raw_text": "Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng", "min_amount_vnd": 4000000, "max_amount_vnd": 6000000}},
            "retrieval_slot_id": "slot_2",
            "retrieval_slot_facet": "penalty",
            "retrieval_rank_score": 68.0,
        }
        seq_results = [
            SequentialRetrievalResult(slot=SequentialEvidenceSlot(id="slot_0", query="mũ bảo hiểm", facet="penalty"), records=s0_recs, status="hit"),
            SequentialRetrievalResult(slot=SequentialEvidenceSlot(id="slot_1", query="điện thoại", facet="penalty"), records=[s1_rec], status="hit"),
            SequentialRetrievalResult(slot=SequentialEvidenceSlot(id="slot_2", query="vượt đèn đỏ", facet="penalty"), records=[s2_rec], status="hit"),
        ]
        contexts = [*s0_recs, s1_rec, s2_rec]
        answer = renderer._extractive_answer(
            "Đi xe máy không đội mũ bảo hiểm, dùng điện thoại và vượt đèn đỏ phạt bao nhiêu?",
            contexts,
            sequential_results=seq_results,
        )
        top_section = answer.split("## Căn cứ áp dụng")[0]
        self.assertIn("400.000 đồng - 600.000 đồng", top_section)
        self.assertIn("800.000 đồng - 1.000.000 đồng", top_section)
        self.assertIn("4.000.000 đồng - 6.000.000 đồng", top_section)
        self.assertIn("5.200.000 đồng - 7.600.000 đồng", top_section)

    def test_ascii_lower_c_translation_equivalence_and_throughput(self):
        """RC5b: C-level str.translate ascii_lower must match legacy NFD loop bit-for-bit at >20x throughput."""
        import re as _re
        import time as _time
        import unicodedata as _ud

        samples = [
            "Nghị định 168/2024/NĐ-CP: Điều khiển xe ô tô, mô tô, gắn máy   đi ngược chiều\n\ttrên cao tốc!",
            "Đèn tín hiệu giao thông; Biển số P.123a “Cấm rẽ trái” — QCVN 41:2024/BGTVT",
            "Ẩm thực, Ắc quy, Ổ cắm, Ức chế, Đỗ xe, tỷ lệ 0,35 mg/lít khí thở",
            "",
        ]
        for s in samples:
            legacy_nfd = _ud.normalize("NFD", s)
            legacy = _re.sub(
                r"\s+",
                " ",
                "".join(ch for ch in legacy_nfd if _ud.category(ch) != "Mn").replace("đ", "d").replace("Đ", "D").lower(),
            ).strip() if s else ""
            self.assertEqual(ascii_lower(s), legacy)

        payload = samples[0] * 1000  # ~92,000 Vietnamese Unicode chars
        t0 = _time.perf_counter()
        out = ascii_lower(payload)
        elapsed_ms = (_time.perf_counter() - t0) * 1000.0
        self.assertTrue(out.startswith("nghi dinh 168/2024/nd-cp"))
        self.assertLess(elapsed_ms, 25.0)

    def test_wrapped_subquestion_isolates_slot_behavior_while_preserving_vehicle_context(self):
        """RC4b: Wrapped 'Riêng hành vi: X. Ngữ cảnh: Y' slots must preserve outer vehicle scope without leaking sibling offenses into BM25 or anchors."""
        records = [
            {
                "id": "nd168_7_2_h",
                "source_chunk_id": "nd168_7_2_h",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "2", "point": "h"},
                "rag_modality": "text",
                "rag_text": "Phạt xe mô tô xe máy không đội mũ bảo hiểm cho người đi mô tô xe máy từ 400.000 đến 600.000 đồng",
                "source_body_exact": "h) Không đội mũ bảo hiểm cho người đi mô tô, xe máy;",
            },
            {
                "id": "nd168_7_4_dd",
                "source_chunk_id": "nd168_7_4_dd",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "4", "point": "đ"},
                "rag_modality": "text",
                "rag_text": "Phạt người đang điều khiển xe mô tô xe gắn máy dùng tay cầm và sử dụng điện thoại thiết bị âm thanh từ 800.000 đến 1.000.000 đồng",
                "source_body_exact": "đ) Người đang điều khiển xe sử dụng ô (dù), thiết bị âm thanh (trừ thiết bị trợ thính), dùng tay cầm và sử dụng điện thoại;",
            },
            {
                "id": "nd168_7_7_c",
                "source_chunk_id": "nd168_7_7_c",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "7", "point": "c"},
                "rag_modality": "text",
                "rag_text": "Phạt người điều khiển xe mô tô xe gắn máy không chấp hành hiệu lệnh của đèn tín hiệu giao thông vượt đèn đỏ từ 4.000.000 đến 6.000.000 đồng",
                "source_body_exact": "c) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông;",
            },
            {
                "id": "nd168_32_3",
                "source_chunk_id": "nd168_32_3",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "32", "clause": "3"},
                "rag_modality": "text",
                "rag_text": "Phạt chủ phương tiện lắp đặt sử dụng thiết bị âm thanh ánh sáng trên xe gây mất trật tự an toàn giao thông",
                "source_body_exact": "3. Lắp đặt, sử dụng thiết bị âm thanh, ánh sáng trên xe gây mất trật tự, an toàn giao thông đường bộ.",
            },
        ]
        store = HybridLegalVectorStore.__new__(HybridLegalVectorStore)
        store.embedder = None
        store.index = None
        store.records = records
        store.documents = [r["rag_text"] for r in records]
        store.bm25 = BM25Okapi([tokenize(d) for d in store.documents])
        store._build_lookup_maps()

        retriever = CustomLegalRetriever(store, _DummyGraphStore(), use_reranker=False)
        planner = LegalQueryPlanner()
        outer_q = (
            "Tối qua tôi đi xe máy không đội mũ bảo hiểm, vừa chạy vừa bấm điện thoại xem bản đồ "
            "rồi vượt luôn đèn đỏ ở ngã tư nhưng may chưa va quẹt ai. Tổng cộng tôi bị phạt bao nhiêu tiền và trừ mấy điểm?"
        )
        plan = planner.rule_plan(outer_q)
        phone_slot = next(
            s for s in plan.subquestions
            if "điện thoại" in retriever._focused_behavior_text(s["query"]).lower() and s["facet"] == "penalty"
        )
        red_slot = next(
            s for s in plan.subquestions
            if "đèn" in retriever._focused_behavior_text(s["query"]).lower() and s["facet"] == "penalty"
        )

        phone_hits = retriever.retrieve_penalty(phone_slot["query"], top_k=3)
        red_hits = retriever.retrieve_penalty(red_slot["query"], top_k=3)

        self.assertEqual(phone_hits[0]["source_chunk_id"], "nd168_7_4_dd")
        self.assertNotIn("nd168_32_3", [r["source_chunk_id"] for r in phone_hits[:2]])
        self.assertEqual(red_hits[0]["source_chunk_id"], "nd168_7_7_c")

    def test_broad_article_prefix_does_not_claim_curated_anchor_bonus_and_pipe_ocr_fines_parse(self):
        """RC2b & RC7b: Whole-article fallback (known_ref_motorbike_penalty, boost=0.9) must not claim +0.05 curated-anchor bonus; OCR pipe-separated parent clauses must parse fine amounts."""
        from src.rag.extractive_fine_calculator import extract_fine_range_vnd

        noisy_art7 = {
            "source_chunk_id": "nd168_7_3_stem",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "3"},
            "source_body_exact": "3. Phạt tiền từ 600.000 đồng đến 800.000 đồng đối với người điều khiển xe máy thực hiện hành vi:",
            "base_retrieval_score": 0.45,
            "retrieval_score": 1.35,
            "retrieval_reasons": ["bm25", "known_ref_motorbike_penalty"],
        }
        targeted_phone = {
            "source_chunk_id": "nd168_7_4_dd",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "4", "point": "đ"},
            "source_body_exact": "đ) Người đang điều khiển xe dùng tay cầm và sử dụng điện thoại;",
            "base_retrieval_score": 0.0,
            "retrieval_score": 30.0,
            "retrieval_reasons": ["known_ref_phone_motorbike_penalty", "known_ref_motorbike_penalty"],
        }
        store = SimpleNamespace(records=[noisy_art7, targeted_phone])
        lookup = LegalDocumentLookup(store)
        ranker = LegalRanker(
            store,
            lookup,
            behavior_search_specs=lambda _q: [],
            focused_behavior_text=lambda q: q,
            use_reranker=False,
        )
        ranked = ranker._rerank("Đi xe máy bấm điện thoại phạt bao nhiêu?", [noisy_art7, targeted_phone], limit=2)
        self.assertEqual(ranked[0]["source_chunk_id"], "nd168_7_4_dd")

        parent_clause_ocr_pipe = {
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "4"},
            "source_body_exact": "4. Phạt tiền từ 800.000 đồng|đến 1.000.000 đồng đối với người Điều khiển xe thực hiện hành vi:",
            "penalties": {"main_penalty": {"raw_text": "Phạt tiền từ 800.000 đồng đến 1.000.000 đồng đối với cá nhân", "min_amount_vnd": None, "max_amount_vnd": None}},
        }
        point_dd = {
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "4", "point": "đ"},
            "source_body_exact": "đ) Người đang điều khiển xe dùng tay cầm và sử dụng điện thoại;",
        }
        parent_map = {("nghi dinh 168/2024/nd-cp", "7", "4"): parent_clause_ocr_pipe}
        self.assertEqual(
            extract_fine_range_vnd(point_dd, parent_map, clean_snippet=lambda s: s),
            (800_000, 1_000_000),
        )

    def test_synthetic_planner_hints_never_trigger_exact_legal_ref_and_integer_ages_map_to_brackets(self):
        """RC8: Planner vehicle hints '(..., Điều 6 và Điều 13)' must not trigger exact_legal_ref; concrete integer ages 14-17 and colloquial owner liability must map to statutory intervals."""
        from src.rag.legal_reference_anchors import known_reference_specs

        records = [
            {
                "id": "ltt_9_6",
                "source_chunk_id": "ltt_9_6",
                "doc_name": "Luật Trật tự ATGT 2024",
                "legal_reference": {"document": "Luật Trật tự ATGT 2024", "article": "9", "clause": "6"},
                "rag_modality": "text",
                "rag_text": "Dùng tay cầm và sử dụng điện thoại hoặc thiết bị điện tử khác khi điều khiển phương tiện đang di chuyển",
                "source_body_exact": "6. Dùng tay cầm và sử dụng điện thoại hoặc thiết bị điện tử khác khi điều khiển phương tiện tham gia giao thông đang di chuyển trên đường bộ.",
            },
            {
                "id": "nd168_6_5_h",
                "source_chunk_id": "nd168_6_5_h",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "6", "clause": "5", "point": "h"},
                "rag_modality": "text",
                "rag_text": "Phạt người điều khiển xe ô tô dùng tay cầm và sử dụng điện thoại khi đang di chuyển trên đường bộ",
                "source_body_exact": "h) Dùng tay cầm và sử dụng điện thoại hoặc các thiết bị điện tử khác khi điều khiển phương tiện tham gia giao thông đang di chuyển trên đường bộ;",
            },
            {
                "id": "nd168_13_12",
                "source_chunk_id": "nd168_13_12",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "13", "clause": "12"},
                "rag_modality": "text",
                "rag_text": "Thu hồi chứng nhận đăng ký xe không đúng số khung số máy của xe ô tô lăn bánh trên đường",
                "source_body_exact": "12. Thu hồi chứng nhận đăng ký xe không do cơ quan có thẩm quyền cấp hoặc không đúng số khung, số động cơ của xe.",
            },
        ]
        store = HybridLegalVectorStore.__new__(HybridLegalVectorStore)
        store.embedder = None
        store.index = None
        store.records = records
        store.documents = [r["rag_text"] for r in records]
        store.bm25 = BM25Okapi([tokenize(d) for d in store.documents])
        store._build_lookup_maps()

        retriever = CustomLegalRetriever(store, _DummyGraphStore(), use_reranker=False)
        synthetic_slot_q = (
            "Tài xế xe công nghệ gắn điện thoại trên giá đỡ trước đầu xe, thỉnh thoảng chạm màn hình nhận cuốc "
            "khi xe đang lăn bánh thì có bị phạt lỗi dùng điện thoại không? "
            "(ô tô, xe chở hàng bốn bánh có gắn động cơ và các loại xe tương tự ô tô, Điều 6 và Điều 13)"
        )
        hits = retriever.retrieve_penalty(synthetic_slot_q, top_k=3)
        reg_record = next((r for r in hits if r["source_chunk_id"] == "nd168_13_12"), None)
        if reg_record is not None:
            self.assertNotIn("exact_legal_ref", reg_record.get("retrieval_reasons") or [])
        self.assertIn(hits[0]["source_chunk_id"], {"nd168_6_5_h", "ltt_9_6"})

        u04_specs = known_reference_specs(
            ascii_lower(
                "Con tôi học lớp 10 mới 15 tuổi lấy xe gắn máy 50cc của bố đi học thì cháu bị phạt thế nào "
                "và bố đứng tên xe có bị phạt lây không?"
            )
        )
        u04_targets = {(doc, art, cl) for doc, art, _reason, cl, _pt, _boost in u04_specs}
        self.assertIn(("Luật Trật tự ATGT 2024 (Tiếp)", "59", "1"), u04_targets)
        self.assertIn(("Nghị định 168/2024/NĐ-CP", "18", "1"), u04_targets)
        self.assertIn(("Nghị định 168/2024/NĐ-CP", "32", "10"), u04_targets)

    def test_rrf_bm25_scale_preservation_table_diacritics_accident_and_livestock_scoping(self):
        """RC9: RRF retrieval_signals must not invert BM25 scale; 'bằng' != 'bảng'; accident/A1 anchors and Art. 11 livestock stay scoped."""
        from src.rag.legal_reference_anchors import known_reference_specs
        from src.rag.query_classifiers import looks_like_table_query_norm

        bm25_target = {
            "source_chunk_id": "nd168_6_3_a",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "6", "clause": "3", "point": "a"},
            "source_body_exact": "a) Điều khiển xe chạy quá tốc độ quy định từ 05 km/h đến dưới 10 km/h;",
            "base_retrieval_score": 0.55,
            "retrieval_score": 0.55,
            "retrieval_reasons": ["bm25"],
        }
        broad_speed_noise = {
            "source_chunk_id": "nd168_6_7_a",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "6", "clause": "7", "point": "a"},
            "source_body_exact": "a) Điều khiển xe chạy quá tốc độ quy định trên 35 km/h;",
            "base_retrieval_score": 0.0,
            "retrieval_score": 11.63,
            "retrieval_reasons": ["known_ref_speed_penalty_car", "lexical_evidence_match"],
        }
        broad_owner_noise = {
            "source_chunk_id": "nd168_32_1",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "32", "clause": "1"},
            "source_body_exact": "1. Phạt chủ phương tiện không sang tên xe.",
            "base_retrieval_score": 0.0,
            "retrieval_score": 9.5,
            "retrieval_reasons": ["known_ref_vehicle_owner_penalty"],
        }
        store = SimpleNamespace(records=[bm25_target, broad_speed_noise, broad_owner_noise])
        lookup = LegalDocumentLookup(store)
        ranker = LegalRanker(
            store,
            lookup,
            behavior_search_specs=lambda _q: [],
            focused_behavior_text=lambda q: q,
            use_reranker=False,
        )
        ranked = ranker._rerank(
            "Ô tô chạy quá tốc độ từ 05 km/h đến dưới 10 km/h bị phạt bao nhiêu?",
            [broad_speed_noise, broad_owner_noise, bm25_target],
            limit=3,
        )
        self.assertEqual(ranked[0]["source_chunk_id"], "nd168_6_3_a")

        planner = LegalQueryPlanner()
        self.assertFalse(looks_like_table_query_norm(ascii_lower("Nộp hồ sơ bằng hình thức nào?"), raw_query="Nộp hồ sơ bằng hình thức nào?"))
        self.assertFalse(looks_like_table_query_norm(ascii_lower("Giấy phép làm bằng vật liệu PET"), raw_query="Giấy phép làm bằng vật liệu PET"))
        self.assertFalse(looks_like_table_query_norm(ascii_lower("Quy định về kích thước thùng xe tải chở hàng"), raw_query="Quy định về kích thước thùng xe tải chở hàng"))
        self.assertTrue(looks_like_table_query_norm(ascii_lower("Bảng mức phạt tốc độ xe ô tô"), raw_query="Bảng mức phạt tốc độ xe ô tô"))
        self.assertNotEqual(planner.rule_plan("Nộp hồ sơ đổi giấy phép lái xe bằng hình thức nào?").intent.value, "table")

        prohibited_acc_specs = known_reference_specs(ascii_lower("Hành vi nghiêm cấm bỏ trốn sau khi gây tai nạn giao thông"))
        self.assertNotIn("80", {art for _doc, art, _r, _cl, _pt, _b in prohibited_acc_specs})
        medical_acc_specs = known_reference_specs(ascii_lower("Cơ sở y tế có trách nhiệm xét nghiệm nồng độ cồn người bị tai nạn giao thông không?"))
        self.assertNotIn("80", {art for _doc, art, _r, _cl, _pt, _b in medical_acc_specs})
        a1_specs = known_reference_specs(ascii_lower("Giấy phép lái xe hạng A1 cho phép điều khiển loại phương tiện nào?"))
        self.assertNotIn("59", {art for _doc, art, _r, _cl, _pt, _b in a1_specs})
        self.assertIn(("Luật Trật tự ATGT 2024 (Tiếp)", "57", "1", "a"), {(doc, art, cl, pt) for doc, art, _r, cl, pt, _b in a1_specs})

        art11_rec = {
            "id": "nd168_11_2_b",
            "source_chunk_id": "nd168_11_2_b",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "11", "clause": "2", "point": "b"},
            "rag_modality": "text",
            "rag_text": "b) Dắt súc vật, dẫn dắt vật nuôi đi vào đường cao tốc trái quy định;",
            "source_body_exact": "b) Dắt súc vật, dẫn dắt vật nuôi đi vào đường cao tốc trái quy định;",
        }
        livestock_store = HybridLegalVectorStore.__new__(HybridLegalVectorStore)
        livestock_store.embedder = None
        livestock_store.index = None
        livestock_store.records = [art11_rec]
        livestock_store.documents = [art11_rec["rag_text"]]
        livestock_store.bm25 = BM25Okapi([tokenize(art11_rec["rag_text"])])
        livestock_store._build_lookup_maps()
        livestock_retriever = CustomLegalRetriever(livestock_store, _DummyGraphStore(), use_reranker=False)
        art11_matches = livestock_retriever._behavior_text_matches(
            "Dẫn dắt vật nuôi đi vào đường cao tốc bị phạt bao nhiêu?"
        )
        self.assertEqual([r["source_chunk_id"] for r in art11_matches], ["nd168_11_2_b"])

    def test_qdrant_vector_store_canonical_clone_fusion_steep_rrf_and_medical_exclusion(self):
        """RC10: QdrantLegalVectorStore must fuse multi-clone chunks by (source_chunk_id, modality), balance steep RRF against uncalibrated cosines, and exclude medical testing from accident rescue boosts."""
        import numpy as np
        from src.rag.qdrant_vector_store import QdrantLegalVectorStore

        qstore = QdrantLegalVectorStore.__new__(QdrantLegalVectorStore)
        qstore.config = SimpleNamespace(qdrant_collection="test_legal")
        qstore.embedder = SimpleNamespace(
            encode=lambda texts, **_kw: np.ones((len(texts), 4), dtype="float32")
        )
        clone_vec = {
            "id": "clone_vec_a",
            "source_chunk_id": "tt35_16_1_b",
            "doc_name": "Thông tư 35/2024/TT-BGTVT",
            "legal_reference": {"document": "Thông tư 35/2024/TT-BGTVT", "article": "16", "clause": "1", "point": "b"},
            "rag_modality": "text",
            "rag_text": "Lưu trữ 03 năm hồ sơ kiểm tra hoàn thành khóa học tại cơ sở đào tạo",
            "source_body_exact": "b) 03 năm đối với: hồ sơ kiểm tra hoàn thành khóa học;",
            "figures": [{"code": "F.1"}],
        }
        clone_bm25 = dict(clone_vec, id="clone_bm25_b", figures=[], tables=[{"id": "T.1"}])
        exact_bm25_only = {
            "id": "nd168_6_3_a",
            "source_chunk_id": "nd168_6_3_a",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "6", "clause": "3", "point": "a"},
            "rag_modality": "text",
            "rag_text": "Chạy quá tốc độ quy định từ 05 km/h đến dưới 10 km/h",
            "source_body_exact": "a) Điều khiển xe chạy quá tốc độ quy định từ 05 km/h đến dưới 10 km/h;",
        }
        mediocre_noise = [
            {
                "id": f"noise_{idx}",
                "source_chunk_id": f"noise_{idx}",
                "doc_name": "Thông tư 35/2024/TT-BGTVT",
                "legal_reference": {"document": "Thông tư 35/2024/TT-BGTVT", "article": "7", "clause": str(idx)},
                "rag_modality": "text",
                "rag_text": f"Quy định chung cơ sở đào tạo mục {idx}",
                "source_body_exact": f"Quy định chung cơ sở đào tạo mục {idx}",
            }
            for idx in range(25)
        ]
        qstore.records = [clone_vec, clone_bm25, exact_bm25_only, *mediocre_noise]
        qstore.documents = [r["rag_text"] for r in qstore.records]
        qstore._build_bm25()
        qstore._build_lookup_maps()

        fake_hits = [
            SimpleNamespace(score=0.78 - i * 0.005, payload={"record": rec})
            for i, rec in enumerate([*mediocre_noise[:18], clone_vec])
        ]
        qstore.client = SimpleNamespace(search=lambda **_kw: fake_hits)

        self.assertEqual(len(qstore.by_ref_prefix("Nghị định 168/2024/NĐ-CP", "6", clause="3")), 1)
        fused = qstore.search("Chạy quá tốc độ quy định từ 05 km/h đến dưới 10 km/h hồ sơ kiểm tra hoàn thành khóa học", top_k=6)
        fused_by_id = {r["source_chunk_id"]: r for r in fused}
        self.assertIn("nd168_6_3_a", fused_by_id)
        self.assertIn("tt35_16_1_b", fused_by_id)
        self.assertEqual(sorted(fused_by_id["tt35_16_1_b"]["retrieval_reasons"]), ["bm25", "qdrant_vector"])
        self.assertTrue(fused_by_id["tt35_16_1_b"].get("figures") and fused_by_id["tt35_16_1_b"].get("tables"))

        acc_rec = {
            "id": "ltt_80_1",
            "source_chunk_id": "ltt_80_1",
            "doc_name": "Luật Trật tự ATGT 2024 (Tiếp)",
            "legal_reference": {"document": "Luật Trật tự ATGT 2024 (Tiếp)", "article": "80", "clause": "1"},
            "rag_modality": "text",
            "rag_text": "Tai nạn giao thông đưa người đi cấp cứu rời hiện trường trình báo",
            "source_body_exact": "Tai nạn giao thông đưa người đi cấp cứu rời hiện trường trình báo",
        }
        tstore = HybridLegalVectorStore.__new__(HybridLegalVectorStore)
        tstore.embedder = None
        tstore.index = None
        tstore.records = [acc_rec]
        tstore.documents = [acc_rec["rag_text"]]
        tstore.bm25 = BM25Okapi([tokenize(acc_rec["rag_text"])])
        tstore._build_lookup_maps()
        tret = CustomLegalRetriever(tstore, _DummyGraphStore(), use_reranker=False)
        med_anchors = tret._topic_anchor_matches("Cơ sở y tế khi tiếp nhận cấp cứu tai nạn giao thông bắt buộc phải làm xét nghiệm gì?")
        self.assertNotIn("topic_accident_rescue_exception", {r for m in med_anchors for r in (m.get("retrieval_reasons") or [])})


if __name__ == "__main__":
    unittest.main()
