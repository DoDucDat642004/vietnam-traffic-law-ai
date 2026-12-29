"""Unit tests for LegalContextAssembler, RRF ranking, Cross-Slot RRF, sign figure binding, and multi-offense fines."""

import unittest
from types import SimpleNamespace

from src.rag.context_assembler import LegalContextAssembler
from src.rag.legal_answer_renderer import LegalAnswerRenderer
from src.rag.legal_document_lookup import LegalDocumentLookup
from src.rag.legal_ranking import LegalRanker
from src.rag.legal_utils import build_vector_metadata, infer_entity_scope, looks_like_table_query
from src.rag.record_expander import expand_record
from src.rag.sequential_retrieval import (
    SequentialEvidenceSlot,
    SequentialRetrievalOrchestrator,
    SequentialRetrievalResult,
)


class _FakeAssemblerStore:
    def __init__(self, records):
        self.records = list(records)

    def by_ref(self, document, article, *, clause=""):
        out = []
        for rec in self.records:
            ref = rec.get("legal_reference") or {}
            if (
                (ref.get("document") or rec.get("doc_name")) == document
                and str(ref.get("article") or "") == str(article)
                and (not clause or str(ref.get("clause") or "") == str(clause))
            ):
                out.append(dict(rec))
        return out

    def by_ref_prefix(self, document, article, *, clause="", point=""):
        out = []
        for rec in self.records:
            ref = rec.get("legal_reference") or {}
            if (ref.get("document") or rec.get("doc_name")) != document:
                continue
            if str(ref.get("article") or "") != str(article):
                continue
            if clause and str(ref.get("clause") or "") != str(clause):
                continue
            if point and str(ref.get("point") or "").lower() != str(point).lower():
                continue
            out.append(dict(rec))
        return out


class ContextAssemblerAndRRFTest(unittest.TestCase):
    def test_entity_scope_and_vector_metadata_derivation(self):
        self.assertEqual(infer_entity_scope("Nghị định 168/2024/NĐ-CP", "6"), "car")
        self.assertEqual(infer_entity_scope("Nghị định 168/2024/NĐ-CP", "7"), "motorbike")
        self.assertEqual(infer_entity_scope("Nghị định 168/2024/NĐ-CP", "32"), "owner")
        self.assertEqual(infer_entity_scope("Nghị định 336/2025/NĐ-CP", "12"), "organization")
        self.assertEqual(infer_entity_scope("Luật Trật tự ATGT 2024", "11"), "all")

        meta = build_vector_metadata({
            "source_chunk_id": "nghị_định_168/2024/nđ-cp_7_7_c_abcdef",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "7", "point": "c"},
            "source_body_exact": "c) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông;",
        })
        self.assertEqual(meta["entity_scope"], "motorbike")

    def test_context_assembler_preserves_seed_order_and_attaches_parent_child_and_sanctions(self):
        records = [
            {
                "source_chunk_id": "nd168_7_7_0",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "7", "point": ""},
                "source_body_exact": "7. Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng đối với một trong các hành vi sau đây:",
            },
            {
                "source_chunk_id": "nd168_7_7_c",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "7", "point": "c"},
                "source_body_exact": "c) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông;",
                "retrieval_rank_score": 80.0,
            },
            {
                "source_chunk_id": "nd168_7_13_b",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "13", "point": "b"},
                "source_body_exact": "b) Thực hiện hành vi quy định tại điểm c khoản 7 Điều này bị trừ 04 điểm giấy phép lái xe;",
            },
            {
                "source_chunk_id": "ltt_59_1_0",
                "doc_name": "Luật Trật tự ATGT 2024 (Tiếp)",
                "legal_reference": {"document": "Luật Trật tự ATGT 2024 (Tiếp)", "article": "59", "clause": "1", "point": ""},
                "source_body_exact": "1. Độ tuổi của người lái xe được quy định như sau:",
                "retrieval_rank_score": 60.0,
            },
            {
                "source_chunk_id": "ltt_59_1_a",
                "doc_name": "Luật Trật tự ATGT 2024 (Tiếp)",
                "legal_reference": {"document": "Luật Trật tự ATGT 2024 (Tiếp)", "article": "59", "clause": "1", "point": "a"},
                "source_body_exact": "a) Người đủ 16 tuổi trở lên được điều khiển xe gắn máy;",
            },
        ]
        store = _FakeAssemblerStore(records)
        assembler = LegalContextAssembler(store)

        seeds = [dict(records[1]), dict(records[3])]
        assembled = assembler.assemble("Xe gắn máy vượt đèn đỏ và bao nhiêu tuổi chạy xe gắn máy", seeds, max_total=10)
        ids = [r["source_chunk_id"] for r in assembled]

        # Seed 0 stays first; stem seed 1 stays ahead of post-seed parent/supplemental additions, with its child point right after it.
        self.assertEqual(ids[0], "nd168_7_7_c")
        self.assertEqual(ids[1], "ltt_59_1_0")
        self.assertEqual(ids[2], "ltt_59_1_a")
        self.assertIn("nd168_7_7_0", ids)
        self.assertIn("nd168_7_13_b", ids)

    def test_rrf_prioritizes_explicit_statute_and_vehicle_scope(self):
        candidates = [
            {
                "source_chunk_id": "nd336_3_3_0",
                "doc_name": "Nghị định 336/2025/NĐ-CP",
                "legal_reference": {"document": "Nghị định 336/2025/NĐ-CP", "article": "3", "clause": "3"},
                "source_body_exact": "Hình thức xử phạt bổ sung tước quyền sử dụng giấy phép.",
                "retrieval_score": 40.0,
                "retrieval_reasons": ["known_chunk_336_supplemental_sanctions"],
            },
            {
                "source_chunk_id": "nd168_5_2_0",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "5", "clause": "2"},
                "source_body_exact": "Trường hợp thực hiện nhiều hành vi vừa bị tước quyền sử dụng giấy phép lái xe vừa bị trừ điểm giấy phép lái xe.",
                "retrieval_score": 64.0,
                "retrieval_reasons": ["known_ref_168_concurrent_suspension_vs_points"],
            },
        ]
        store = SimpleNamespace(records=candidates)
        lookup = LegalDocumentLookup(store)
        ranker = LegalRanker(
            store,
            lookup,
            behavior_search_specs=lambda _q: [],
            focused_behavior_text=lambda q: q,
            use_reranker=False,
        )
        ranked = ranker._rerank(
            "Theo Nghị định 168/2024/NĐ-CP, tài xế thực hiện nhiều hành vi vừa bị tước GPLX vừa bị trừ điểm thì áp dụng thế nào?",
            [dict(c) for c in candidates],
            limit=2,
        )
        self.assertEqual(ranked[0]["source_chunk_id"], "nd168_5_2_0")

    def test_cross_slot_rrf_fuses_canonical_provisions_across_slots(self):
        orch = SequentialRetrievalOrchestrator(retriever=None, generator_fn=lambda *_a, **_kw: "")
        s0 = SequentialEvidenceSlot(id="slot_0", query="q0", facet="rule", priority=1)
        s1 = SequentialEvidenceSlot(id="slot_1", query="q1", facet="penalty", priority=2)
        shared_rec_a = {
            "source_chunk_id": "nd168_7_7_c",
            "doc_name": "Nghị định 168/2024/NĐ-CP",
            "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "7", "point": "c"},
            "retrieval_rank_score": 40.0,
            "retrieval_reasons": ["slot_0_hit"],
        }
        shared_rec_b = dict(shared_rec_a, retrieval_rank_score=52.0, retrieval_reasons=["slot_1_hit"])
        solo_rec = {
            "source_chunk_id": "ltt_11_4_0",
            "doc_name": "Luật Trật tự ATGT 2024",
            "legal_reference": {"document": "Luật Trật tự ATGT 2024", "article": "11", "clause": "4", "point": ""},
            "retrieval_rank_score": 60.0,
            "retrieval_reasons": ["slot_0_top"],
        }
        results = [
            SequentialRetrievalResult(slot=s0, records=[solo_rec, shared_rec_a], status="hit"),
            SequentialRetrievalResult(slot=s1, records=[shared_rec_b], status="hit"),
        ]
        fused = orch._rank_accumulated_records([solo_rec, shared_rec_a], [s0, s1], max_contexts=4, results=results)
        self.assertEqual(fused[0]["source_chunk_id"], "nd168_7_7_c")
        self.assertEqual(set(fused[0]["retrieval_reasons"]), {"slot_0_hit", "slot_1_hit"})

    def test_table_query_guard_excludes_preposition_bang_and_billboards(self):
        self.assertFalse(looks_like_table_query("Lùi xe trên cao tốc bằng ô tô bị phạt bao nhiêu?"))
        self.assertFalse(looks_like_table_query("Lắp đặt bảng quảng cáo ngoài trời tại nút giao thông"))
        self.assertTrue(looks_like_table_query("Tra bảng tốc độ tối đa trong phụ lục QCVN 41"))

    def test_record_expander_binds_figure_by_sign_code_and_multi_offense_totals(self):
        expanded = expand_record({
            "source_chunk_id": "qcvn_multi_sign",
            "doc_name": "QCVN 41:2024 (Thông tư 51/2024)",
            "source_body_exact": "Biển số P.102: Cấm đi ngược chiều.",
            "figures": [
                {"id": "f1", "code": "P.101", "name": "Đường cấm", "caption": "Tròn trắng viền đỏ"},
                {"id": "f2", "code": "P.102", "name": "Cấm đi ngược chiều", "caption": "Nền đỏ gạch ngang trắng"},
            ],
            "figure": {"id": "f1", "code": "P.101", "name": "Đường cấm", "caption": "Tròn trắng viền đỏ"},
            "sign_info": {"sign_code": "P.102"},
        })
        renderer = LegalAnswerRenderer()
        info = renderer._sign_info(expanded[0])
        self.assertEqual(info["code"], "P.102")
        self.assertEqual(info["name"], "Cấm đi ngược chiều")
        self.assertIn("Nền đỏ", info["visual"])

        contexts = [
            {
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "2"},
                "source_body_exact": "2. Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với hành vi sau:",
            },
            {
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "2", "point": "h"},
                "source_body_exact": "h) Không đội mũ bảo hiểm cho người đi mô tô, xe máy;",
            },
            {
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "7"},
                "source_body_exact": "7. Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng đối với hành vi sau:",
            },
            {
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "7", "point": "c"},
                "source_body_exact": "c) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông;",
            },
        ]
        summary = renderer._multi_offense_fine_summary(
            "Đi xe máy không đội mũ bảo hiểm và vượt đèn đỏ bị phạt bao nhiêu?",
            contexts,
        )
        self.assertIn("4.400.000 đồng - 6.600.000 đồng", summary)


if __name__ == "__main__":
    unittest.main()
