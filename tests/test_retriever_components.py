import unittest
from types import SimpleNamespace

from src.rag.legal_aggregation import LegalAggregator
from src.rag.legal_document_lookup import LegalDocumentLookup
from src.rag.legal_ranking import LegalRanker


class LegalDocumentLookupTest(unittest.TestCase):
    def setUp(self):
        self.records = [
            {
                "source_chunk_id": "nd168-d1",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "1"},
                "source_body_exact": "Điều 1. Phạm vi điều chỉnh",
            },
            {
                "source_chunk_id": "nd168-d6",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "6"},
                "source_body_exact": "Điều 6. Xử phạt người điều khiển xe ô tô",
            },
            {
                "source_chunk_id": "nd168-d6-k1",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "6", "clause": "1"},
                "source_body_exact": "Khoản 1 phạt tiền từ 400.000 đồng đến 600.000 đồng",
            },
        ]
        self.lookup = LegalDocumentLookup(SimpleNamespace(records=self.records))

    def test_matching_documents_resolves_aliases(self):
        self.assertEqual(
            self.lookup._matching_documents("Theo Nghị định 168/2024 có bao nhiêu điều?"),
            ["Nghị định 168/2024/NĐ-CP"],
        )
        self.assertEqual(
            self.lookup._inferred_document_scope("Mức phạt hành vi vi phạm trạm thu phí điện tử"),
            ["Nghị định 336/2025/NĐ-CP"],
        )

    def test_document_article_rows_only_counts_direct_article_headings(self):
        rows = self.lookup._document_article_rows(["Nghị định 168/2024/NĐ-CP"])
        self.assertEqual([r["article"] for r in rows], ["1", "6"])

    def test_article_sort_key_orders_article_clause_point(self):
        items = [
            {"legal_reference": {"article": "6", "clause": "2", "point": "b"}},
            {"legal_reference": {"article": "6", "clause": "2", "point": "a"}},
            {"legal_reference": {"article": "6", "clause": "1", "point": ""}},
        ]
        ordered = sorted(items, key=self.lookup._article_sort_key)
        self.assertEqual(
            [(i["legal_reference"]["clause"], i["legal_reference"]["point"]) for i in ordered],
            [("1", ""), ("2", "a"), ("2", "b")],
        )


class LegalAggregatorTest(unittest.TestCase):
    def setUp(self):
        self.records = [
            {
                "source_chunk_id": "fine-low",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "1"},
                "source_body_exact": "Phạt tiền từ 200.000 đồng đến 400.000 đồng đối với hành vi vi phạm.",
            },
            {
                "source_chunk_id": "fine-high",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "6", "clause": "11"},
                "source_body_exact": "Phạt tiền từ 30 triệu đồng đến 40 triệu đồng đối với hành vi vi phạm nồng độ cồn.",
            },
            {
                "source_chunk_id": "points-10",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "6", "clause": "16"},
                "source_body_exact": "Ngoài việc bị áp dụng hình thức xử phạt, người điều khiển xe thực hiện hành vi vi phạm bị trừ 10 điểm giấy phép lái xe.",
            },
        ]
        store = SimpleNamespace(records=self.records)
        lookup = LegalDocumentLookup(store)
        self.aggregator = LegalAggregator(store, lookup)

    def test_money_values_parses_vnd_and_millions(self):
        self.assertEqual(
            self.aggregator._money_values("Phạt tiền từ 400.000 đồng đến 4,5 triệu đồng"),
            [400000, 4500000],
        )

    def test_fine_aggregation_ranks_highest_first(self):
        res = self.aggregator.retrieve_aggregation("Mức phạt tiền cao nhất trong Nghị định 168 là bao nhiêu?", top_k=5)
        self.assertEqual(res[0]["rag_modality"], "aggregation")
        self.assertIn("40.000.000 đồng", res[0]["source_body_exact"])
        self.assertEqual(res[1]["source_chunk_id"], "fine-high")

    def test_point_aggregation_extracts_max_deduction(self):
        res = self.aggregator.retrieve_aggregation("Mức trừ điểm GPLX cao nhất là bao nhiêu?", top_k=5)
        self.assertIn("| 1 | 10 |", res[0]["source_body_exact"])


class LegalRankerTest(unittest.TestCase):
    def setUp(self):
        self.records = [
            {
                "source_chunk_id": "c1",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "7", "clause": "6"},
                "source_body_exact": "Điều khiển xe mô tô không chấp hành hiệu lệnh của đèn tín hiệu giao thông.",
                "retrieval_score": 1.0,
                "retrieval_reasons": ["seed"],
            },
            {
                "source_chunk_id": "c2",
                "doc_name": "Nghị định 168/2024/NĐ-CP",
                "legal_reference": {"document": "Nghị định 168/2024/NĐ-CP", "article": "6", "clause": "9"},
                "source_body_exact": "Điều khiển xe ô tô không chấp hành hiệu lệnh của đèn tín hiệu giao thông.",
                "retrieval_score": 1.0,
                "retrieval_reasons": ["seed"],
            },
        ]
        store = SimpleNamespace(records=self.records)
        lookup = LegalDocumentLookup(store)
        self.ranker = LegalRanker(
            store,
            lookup,
            behavior_search_specs=lambda _qa: [],
            focused_behavior_text=lambda q: q,
            use_reranker=False,
        )

    def test_vehicle_scope_boost_prioritizes_motorbike_article_7(self):
        boosted = self.ranker._vehicle_scope_boost(
            "Xe máy vượt đèn đỏ phạt bao nhiêu?",
            [dict(r) for r in self.records],
        )
        by_id = {r["source_chunk_id"]: r for r in boosted}
        self.assertGreater(by_id["c1"]["retrieval_score"], by_id["c2"]["retrieval_score"])
        self.assertIn("vehicle_scope_boost", by_id["c1"]["retrieval_reasons"])

    def test_dedupe_merges_scores_and_reasons(self):
        dup = [
            dict(self.records[0], retrieval_score=2.0, retrieval_reasons=["a"]),
            dict(self.records[0], retrieval_score=5.0, retrieval_reasons=["b"]),
        ]
        deduped = self.ranker._dedupe(dup)
        self.assertEqual(len(deduped), 1)
        self.assertAlmostEqual(deduped[0]["retrieval_score"], 5.1)
        self.assertEqual(deduped[0]["retrieval_reasons"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
